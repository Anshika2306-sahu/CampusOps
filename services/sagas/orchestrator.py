"""
Step 10 — Problem 3: Distributed Saga Orchestrator.

Coordinates multi-step workflows across independent services where holding a
single database lock is impossible. Every forward step `T_i` can pair with an
idempotent compensating action `C_i` (undo):

    T_1 -> T_2 -> T_3 (FAIL) ==> C_2 -> C_1

Progress is persisted in `saga_executions` after every step and compensation so
incomplete sagas can resume or finish rolling back after a process crash.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union

from sqlalchemy.orm import sessionmaker

if __package__ and __package__.startswith("campusops."):
    from campusops.database import SessionLocal
    from campusops.models.resilience import SagaExecution
else:
    try:
        from database import SessionLocal
        from models.resilience import SagaExecution
    except ImportError:
        from campusops.database import SessionLocal
        from campusops.models.resilience import SagaExecution

logger = logging.getLogger(__name__)

StepCallable = Callable[[dict[str, Any]], Awaitable[Any] | Any]


@dataclass(frozen=True)
class SagaStep:
    """Single forward + optional compensating step in a Saga."""

    name: str
    action: StepCallable
    compensate: Optional[StepCallable] = None
    max_action_retries: int = 1
    max_comp_retries: int = 5


@dataclass(frozen=True)
class SagaDefinition:
    """Named ordered sequence of SagaSteps."""

    saga_type: str
    steps: tuple[SagaStep, ...] | list[SagaStep]


@dataclass(frozen=True)
class SagaExecutionResult:
    """Structured outcome returned after running or recovering a Saga."""

    saga_id: str
    saga_type: str
    status: str  # "completed" | "rolled_back" | "compensation_failed"
    step_results: dict[str, Any]
    compensated_steps: list[str]
    failed_step: Optional[str] = None
    error_message: Optional[str] = None
    context: dict[str, Any] = field(default_factory=dict)


async def _invoke_step_fn(fn: StepCallable, ctx: dict[str, Any]) -> Any:
    result = fn(ctx)
    if inspect.isawaitable(result):
        return await result
    return result


class SagaOrchestrator:
    """
    Persistent Saga state machine supporting:
    - Forward step execution with optional transient retries
    - Reverse compensating rollback with idempotent retry backoff
    - Crash recovery for `running` / `compensating` records in `saga_executions`
    """

    def __init__(
        self,
        *,
        session_factory: sessionmaker = SessionLocal,
        clock: Optional[Callable[[], float]] = None,
        comp_retry_base_delay: float = 0.05,
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock or time.time
        self._comp_retry_base_delay = float(comp_retry_base_delay)
        self._registry: dict[str, SagaDefinition] = {}

    def register_saga(self, definition: SagaDefinition) -> None:
        self._registry[definition.saga_type] = definition

    def get_definition(self, saga_type: str) -> SagaDefinition:
        if saga_type not in self._registry:
            raise KeyError(f"Saga '{saga_type}' is not registered.")
        return self._registry[saga_type]

    def _create_record(
        self,
        *,
        saga_type: str,
        user_id: str,
        context: dict[str, Any],
        saga_id: Optional[str] = None,
    ) -> str:
        resolved_id = saga_id or str(uuid.uuid4())
        now = self._clock()
        db = self._session_factory()
        try:
            row = SagaExecution(
                saga_id=resolved_id,
                saga_type=saga_type,
                user_id=user_id,
                current_step=0,
                status="running",
                context_json=json.dumps(context, default=str),
                step_results_json="{}",
                compensated_steps_json="[]",
                error_message=None,
                created_at=now,
                completed_at=None,
            )
            db.add(row)
            db.commit()
            return resolved_id
        finally:
            db.close()

    def _update_record(
        self,
        saga_id: str,
        *,
        current_step: Optional[int] = None,
        status: Optional[str] = None,
        context: Optional[dict[str, Any]] = None,
        step_results: Optional[dict[str, Any]] = None,
        compensated_steps: Optional[list[str]] = None,
        error_message: Optional[str] = None,
        completed: bool = False,
    ) -> None:
        db = self._session_factory()
        try:
            row = db.query(SagaExecution).filter(SagaExecution.saga_id == saga_id).first()
            if row is None:
                return
            if current_step is not None:
                row.current_step = int(current_step)
            if status is not None:
                row.status = status
            if context is not None:
                row.context_json = json.dumps(context, default=str)
            if step_results is not None:
                row.step_results_json = json.dumps(step_results, default=str)
            if compensated_steps is not None:
                row.compensated_steps_json = json.dumps(compensated_steps, default=str)
            if error_message is not None:
                row.error_message = error_message[:2000]
            if completed:
                row.completed_at = self._clock()
            db.commit()
        finally:
            db.close()

    async def _run_step_with_retries(
        self,
        step: SagaStep,
        ctx: dict[str, Any],
    ) -> Any:
        attempts = max(1, int(step.max_action_retries))
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                return await _invoke_step_fn(step.action, ctx)
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < attempts and self._comp_retry_base_delay > 0:
                    await asyncio.sleep(self._comp_retry_base_delay * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def _compensate_step_with_retries(
        self,
        step: SagaStep,
        ctx: dict[str, Any],
    ) -> None:
        if step.compensate is None:
            return
        attempts = max(1, int(step.max_comp_retries))
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                await _invoke_step_fn(step.compensate, ctx)
                return
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Compensating step '%s' failed (attempt %d/%d): %s",
                    step.name,
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt + 1 < attempts and self._comp_retry_base_delay > 0:
                    await asyncio.sleep(self._comp_retry_base_delay * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def _execute_from_state(
        self,
        *,
        saga_id: str,
        definition: SagaDefinition,
        start_step: int,
        initial_status: str,
        context: dict[str, Any],
        step_results: dict[str, Any],
        compensated_steps: list[str],
        existing_error: Optional[str] = None,
    ) -> SagaExecutionResult:
        steps = list(definition.steps)
        failed_step_name: Optional[str] = None
        error_message = existing_error

        if initial_status == "running":
            for idx in range(start_step, len(steps)):
                step = steps[idx]
                try:
                    step_ctx = {
                        **context,
                        "saga_id": saga_id,
                        "step_results": dict(step_results),
                    }
                    output = await self._run_step_with_retries(step, step_ctx)
                    step_results[step.name] = output
                    if isinstance(output, dict):
                        context[step.name] = output
                    self._update_record(
                        saga_id,
                        current_step=idx + 1,
                        context=context,
                        step_results=step_results,
                    )
                except Exception as exc:
                    failed_step_name = step.name
                    error_message = f"Step '{step.name}' failed: {exc}"
                    logger.warning("Saga %s (%s) %s", saga_id, definition.saga_type, error_message)
                    self._update_record(
                        saga_id,
                        current_step=idx,
                        status="compensating",
                        error_message=error_message,
                    )
                    initial_status = "compensating"
                    start_step = idx
                    break
            else:
                self._update_record(
                    saga_id,
                    current_step=len(steps),
                    status="completed",
                    context=context,
                    step_results=step_results,
                    completed=True,
                )
                return SagaExecutionResult(
                    saga_id=saga_id,
                    saga_type=definition.saga_type,
                    status="completed",
                    step_results=step_results,
                    compensated_steps=compensated_steps,
                    context=context,
                )

        # Reverse compensation for completed steps [start_step - 1 .. 0]
        comp_errors: list[str] = []
        for idx in range(min(start_step, len(steps)) - 1, -1, -1):
            step = steps[idx]
            if step.compensate is None:
                continue
            if step.name in compensated_steps:
                continue
            try:
                undo_ctx = {
                    **context,
                    "saga_id": saga_id,
                    "step_results": dict(step_results),
                }
                await self._compensate_step_with_retries(step, undo_ctx)
                compensated_steps.append(step.name)
                self._update_record(
                    saga_id,
                    compensated_steps=compensated_steps,
                )
            except Exception as comp_exc:
                comp_errors.append(f"{step.name}: {comp_exc}")

        if comp_errors:
            final_error = f"{error_message or 'Saga failed'} | Compensation errors: {'; '.join(comp_errors)}"
            self._update_record(
                saga_id,
                status="compensation_failed",
                error_message=final_error,
                completed=True,
            )
            return SagaExecutionResult(
                saga_id=saga_id,
                saga_type=definition.saga_type,
                status="compensation_failed",
                step_results=step_results,
                compensated_steps=compensated_steps,
                failed_step=failed_step_name,
                error_message=final_error,
                context=context,
            )

        self._update_record(
            saga_id,
            status="rolled_back",
            compensated_steps=compensated_steps,
            completed=True,
        )
        return SagaExecutionResult(
            saga_id=saga_id,
            saga_type=definition.saga_type,
            status="rolled_back",
            step_results=step_results,
            compensated_steps=compensated_steps,
            failed_step=failed_step_name,
            error_message=error_message,
            context=context,
        )

    async def run(
        self,
        saga: Union[str, SagaDefinition],
        *,
        user_id: str,
        context: Optional[dict[str, Any]] = None,
        saga_id: Optional[str] = None,
    ) -> SagaExecutionResult:
        """Executes a Saga forward and automatically rolls back on failure."""
        definition = self.get_definition(saga) if isinstance(saga, str) else saga
        working_ctx = dict(context or {})
        resolved_id = self._create_record(
            saga_type=definition.saga_type,
            user_id=user_id,
            context=working_ctx,
            saga_id=saga_id,
        )
        return await self._execute_from_state(
            saga_id=resolved_id,
            definition=definition,
            start_step=0,
            initial_status="running",
            context=working_ctx,
            step_results={},
            compensated_steps=[],
        )

    async def recover_incomplete_sagas(
        self,
        *,
        user_id: Optional[str] = None,
    ) -> list[SagaExecutionResult]:
        """
        Resumes or finishes compensating any `running` / `compensating` sagas
        left incomplete after a process crash.
        """
        db = self._session_factory()
        try:
            q = db.query(SagaExecution).filter(
                SagaExecution.status.in_(["running", "compensating"])
            )
            if user_id is not None:
                q = q.filter(SagaExecution.user_id == user_id)
            rows = q.order_by(SagaExecution.created_at.asc()).all()
            snapshots = [
                {
                    "saga_id": r.saga_id,
                    "saga_type": r.saga_type,
                    "current_step": r.current_step,
                    "status": r.status,
                    "context": json.loads(r.context_json),
                    "step_results": json.loads(r.step_results_json),
                    "compensated_steps": json.loads(r.compensated_steps_json),
                    "error_message": r.error_message,
                }
                for r in rows
            ]
        finally:
            db.close()

        results: list[SagaExecutionResult] = []
        for snap in snapshots:
            if snap["saga_type"] not in self._registry:
                continue
            definition = self._registry[snap["saga_type"]]
            # For crash recovery of an active `running` saga, start compensation if
            # step_results already completed, or continue forward from current_step.
            res = await self._execute_from_state(
                saga_id=snap["saga_id"],
                definition=definition,
                start_step=int(snap["current_step"]),
                initial_status=snap["status"],
                context=snap["context"],
                step_results=snap["step_results"],
                compensated_steps=snap["compensated_steps"],
                existing_error=snap["error_message"],
            )
            results.append(res)
        return results

    def get_execution(self, saga_id: str) -> Optional[SagaExecution]:
        db = self._session_factory()
        try:
            row = db.query(SagaExecution).filter(SagaExecution.saga_id == saga_id).first()
            if row is not None:
                db.expunge(row)
            return row
        finally:
            db.close()

    def clear_all_sqlite(self) -> int:
        db = self._session_factory()
        try:
            deleted = db.query(SagaExecution).delete()
            db.commit()
            return int(deleted)
        finally:
            db.close()


# ---------------------------------------------------------------------------
# Concrete CampusOps Saga Builders (Hostel Room Transfer & No-Dues Clearance)
# ---------------------------------------------------------------------------


def build_hostel_room_transfer_saga(
    *,
    cancel_old_room: StepCallable,
    restore_old_room: StepCallable,
    assign_new_room: StepCallable,
    revoke_new_room: StepCallable,
    update_fee_ledger: StepCallable,
    revert_fee_ledger: Optional[StepCallable] = None,
    max_comp_retries: int = 5,
) -> SagaDefinition:
    """
    Hostel Room Transfer Saga:
    1. Cancel old room allocation   <-> Restore old room allocation
    2. Assign new room allocation   <-> Revoke new room allocation
    3. Update fee ledger            <-> Revert fee ledger (optional)
    """
    return SagaDefinition(
        saga_type="hostel_room_transfer",
        steps=[
            SagaStep(
                name="cancel_old_room",
                action=cancel_old_room,
                compensate=restore_old_room,
                max_comp_retries=max_comp_retries,
            ),
            SagaStep(
                name="assign_new_room",
                action=assign_new_room,
                compensate=revoke_new_room,
                max_comp_retries=max_comp_retries,
            ),
            SagaStep(
                name="update_fee_ledger",
                action=update_fee_ledger,
                compensate=revert_fee_ledger,
                max_comp_retries=max_comp_retries,
            ),
        ],
    )


def build_no_dues_clearance_saga(
    *,
    check_library_dues: StepCallable,
    check_hostel_dues: StepCallable,
    check_sports_dues: StepCallable,
    check_lab_dues: StepCallable,
    generate_clearance_certificate: StepCallable,
    revoke_certificate: Optional[StepCallable] = None,
) -> SagaDefinition:
    """
    No-Dues Clearance Saga:
    Library -> Hostel -> Sports -> Labs -> Generate Clearance Certificate.
    If any department check raises an error, earlier read checks require no undo
    and the certificate step is never reached.
    """
    return SagaDefinition(
        saga_type="no_dues_clearance",
        steps=[
            SagaStep(name="check_library_dues", action=check_library_dues),
            SagaStep(name="check_hostel_dues", action=check_hostel_dues),
            SagaStep(name="check_sports_dues", action=check_sports_dues),
            SagaStep(name="check_lab_dues", action=check_lab_dues),
            SagaStep(
                name="generate_clearance_certificate",
                action=generate_clearance_certificate,
                compensate=revoke_certificate,
            ),
        ],
    )


saga_orchestrator = SagaOrchestrator()
