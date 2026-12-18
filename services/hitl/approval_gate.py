"""
Step 10 — Problem 5: Human-in-the-Loop (HITL) Approval & Undo Gate.

Risk Tiers:
- Tier 1 (Auto-Execute): Read-only queries (`get_my_attendance`, `get_my_grades`, `get_fee_status`, ...).
- Tier 2 (5-Minute Undo Window): Reversible writes (`apply_outpass`, `renew_book`, `report_maintenance`).
  Executes immediately (protected by Idempotency + Outbox) and opens a 300s undo window.
- Tier 3 (Hard Human Approval + 10-Minute Post-Approval Undo Window):
  High-risk / financial / official actions (`apply_revaluation`, `request_noc`, ...).
  Pauses as `pending_approval` (24h TTL) until a human approver approves; once approved
  and executed, keeps a 600s (10-minute) undo window in case of an accidental approval.
"""

from __future__ import annotations

import inspect
import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Awaitable, Callable, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import sessionmaker

if __package__ and __package__.startswith("campusops."):
    from campusops.database import SessionLocal
    from campusops.models.resilience import ApprovalRequest
    from campusops.services.resilience.db_synchronization import enqueue_outbox_event
    from campusops.services.resilience.idempotency import (
        IdempotencyManager,
        idempotency_manager as default_idempotency_manager,
    )
else:
    try:
        from database import SessionLocal
        from models.resilience import ApprovalRequest
        from services.resilience.db_synchronization import enqueue_outbox_event
        from services.resilience.idempotency import (
            IdempotencyManager,
            idempotency_manager as default_idempotency_manager,
        )
    except ImportError:
        from campusops.database import SessionLocal
        from campusops.models.resilience import ApprovalRequest
        from campusops.services.resilience.db_synchronization import enqueue_outbox_event
        from campusops.services.resilience.idempotency import (
            IdempotencyManager,
            idempotency_manager as default_idempotency_manager,
        )

logger = logging.getLogger(__name__)

TIER2_UNDO_WINDOW_SECONDS = 300    # 5 minutes
TIER3_UNDO_WINDOW_SECONDS = 600    # 10 minutes post-approval
TIER3_APPROVAL_TTL_SECONDS = 86400  # 24 hours

ExecuteHandler = Callable[[dict[str, Any]], Awaitable[Any] | Any]
UndoHandler = Callable[[dict[str, Any], Any], Awaitable[Any] | Any]


class RiskTier(IntEnum):
    TIER_1_AUTO = 1
    TIER_2_UNDO_WINDOW = 2
    TIER_3_HARD_APPROVAL = 3


DEFAULT_ACTION_TIERS: dict[str, RiskTier] = {
    # Tier 1: Auto-Execute (Read-Only)
    "get_my_attendance": RiskTier.TIER_1_AUTO,
    "get_my_grades": RiskTier.TIER_1_AUTO,
    "get_fee_status": RiskTier.TIER_1_AUTO,
    "get_erp_website_info": RiskTier.TIER_1_AUTO,
    "search_catalog": RiskTier.TIER_1_AUTO,
    "get_mess_menu": RiskTier.TIER_1_AUTO,
    "get_exam_schedule": RiskTier.TIER_1_AUTO,
    # Tier 2: Execute immediately with 5-minute undo window
    "apply_outpass": RiskTier.TIER_2_UNDO_WINDOW,
    "renew_book": RiskTier.TIER_2_UNDO_WINDOW,
    "report_maintenance": RiskTier.TIER_2_UNDO_WINDOW,
    # Tier 3: Hard approval + 10-minute post-approval undo window
    "apply_revaluation": RiskTier.TIER_3_HARD_APPROVAL,
    "request_noc": RiskTier.TIER_3_HARD_APPROVAL,
    "apply_fee_installment": RiskTier.TIER_3_HARD_APPROVAL,
    "hostel_room_transfer": RiskTier.TIER_3_HARD_APPROVAL,
}


class ApprovalError(HTTPException):
    """Base HTTP-aware exception for HITL approval & undo errors."""


class ApprovalNotFoundError(ApprovalError):
    def __init__(self, request_id: str) -> None:
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "APPROVAL_NOT_FOUND", "message": f"Approval request '{request_id}' not found."},
        )


class ApprovalStateError(ApprovalError):
    def __init__(self, message: str) -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error": "INVALID_APPROVAL_STATE", "message": message},
        )


class ApprovalExpiredError(ApprovalError):
    def __init__(self, request_id: str) -> None:
        super().__init__(
            status_code=status.HTTP_410_GONE,
            detail={
                "error": "APPROVAL_EXPIRED",
                "message": f"Approval request '{request_id}' expired after 24 hours.",
            },
        )


class UndoWindowExpiredError(ApprovalError):
    def __init__(self, request_id: str, risk_tier: int) -> None:
        mins = 5 if risk_tier == RiskTier.TIER_2_UNDO_WINDOW else 10
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "UNDO_WINDOW_EXPIRED",
                "message": f"The {mins}-minute undo window for request '{request_id}' has expired.",
            },
        )


class ApprovalForbiddenError(ApprovalError):
    def __init__(self, message: str) -> None:
        super().__init__(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "APPROVAL_FORBIDDEN", "message": message},
        )


@dataclass(frozen=True)
class RegisteredAction:
    action_type: str
    risk_tier: RiskTier
    execute_fn: ExecuteHandler
    undo_fn: Optional[UndoHandler] = None
    outbox_event_type: Optional[str] = None
    undo_outbox_event_type: Optional[str] = None


@dataclass(frozen=True)
class GateDecision:
    status: str  # "executed" | "pending_approval" | "undone" | "rejected"
    risk_tier: int
    request_id: Optional[str] = None
    result: Any = None
    undo_expires_at: Optional[float] = None
    expires_at: Optional[float] = None
    message: str = ""


async def _call_maybe_async(fn: Callable[..., Any], *args: Any) -> Any:
    res = fn(*args)
    if inspect.isawaitable(res):
        return await res
    return res


class ApprovalGate:
    """
    HITL Risk-Tier & Undo Engine backed by `approval_requests`, integrated
    with Idempotency (no double-executes/double-approvals) and Outbox (ERP sync).
    """

    def __init__(
        self,
        *,
        session_factory: sessionmaker = SessionLocal,
        clock: Optional[Callable[[], float]] = None,
        idempotency: Optional[IdempotencyManager] = None,
        tier2_undo_seconds: int = TIER2_UNDO_WINDOW_SECONDS,
        tier3_undo_seconds: int = TIER3_UNDO_WINDOW_SECONDS,
        approval_ttl_seconds: int = TIER3_APPROVAL_TTL_SECONDS,
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock or time.time
        self._idempotency = idempotency or default_idempotency_manager
        self.tier2_undo_seconds = int(tier2_undo_seconds)
        self.tier3_undo_seconds = int(tier3_undo_seconds)
        self.approval_ttl_seconds = int(approval_ttl_seconds)
        self._tier_overrides: dict[str, RiskTier] = dict(DEFAULT_ACTION_TIERS)
        self._registry: dict[str, RegisteredAction] = {}

    def classify_action(self, action_type: str) -> RiskTier:
        """Classifies an action into Tier 1/2/3; unknown actions fail-closed to Tier 3."""
        return self._tier_overrides.get(action_type.strip(), RiskTier.TIER_3_HARD_APPROVAL)

    def register_action(
        self,
        action_type: str,
        *,
        execute_fn: ExecuteHandler,
        undo_fn: Optional[UndoHandler] = None,
        risk_tier: Optional[RiskTier] = None,
        outbox_event_type: Optional[str] = None,
        undo_outbox_event_type: Optional[str] = None,
    ) -> None:
        tier = risk_tier if risk_tier is not None else self.classify_action(action_type)
        self._tier_overrides[action_type] = tier
        self._registry[action_type] = RegisteredAction(
            action_type=action_type,
            risk_tier=tier,
            execute_fn=execute_fn,
            undo_fn=undo_fn,
            outbox_event_type=outbox_event_type,
            undo_outbox_event_type=undo_outbox_event_type,
        )

    def _resolve_handlers(
        self,
        action_type: str,
        execute_fn: Optional[ExecuteHandler],
        undo_fn: Optional[UndoHandler],
    ) -> tuple[Optional[ExecuteHandler], Optional[UndoHandler], Optional[str], Optional[str]]:
        reg = self._registry.get(action_type)
        resolved_exec = execute_fn or (reg.execute_fn if reg else None)
        resolved_undo = undo_fn or (reg.undo_fn if reg else None)
        outbox_type = reg.outbox_event_type if reg else None
        undo_outbox_type = reg.undo_outbox_event_type if reg else None
        return resolved_exec, resolved_undo, outbox_type, undo_outbox_type

    async def execute_or_request(
        self,
        *,
        user_id: str,
        session_id: str,
        action_type: str,
        params: dict[str, Any],
        execute_fn: Optional[ExecuteHandler] = None,
        undo_fn: Optional[UndoHandler] = None,
        idempotency_key: Optional[str] = None,
        outbox_event_type: Optional[str] = None,
    ) -> GateDecision:
        """
        Evaluates action risk tier and either:
        - Tier 1: executes immediately
        - Tier 2: executes idempotently + opens 5-minute undo window
        - Tier 3: creates `pending_approval` request (24h TTL) and pauses
        """
        tier = self.classify_action(action_type)
        resolved_exec, _, reg_outbox, _ = self._resolve_handlers(action_type, execute_fn, undo_fn)
        effective_outbox = outbox_event_type or reg_outbox

        if tier == RiskTier.TIER_1_AUTO:
            if resolved_exec is None:
                raise ApprovalStateError(f"No handler registered for Tier 1 action '{action_type}'.")
            output = await _call_maybe_async(resolved_exec, dict(params))
            return GateDecision(
                status="executed",
                risk_tier=int(tier),
                result=output,
                message=f"Tier 1 action '{action_type}' executed automatically.",
            )

        if tier == RiskTier.TIER_2_UNDO_WINDOW:
            if resolved_exec is None:
                raise ApprovalStateError(f"No handler registered for Tier 2 action '{action_type}'.")

            async def _run_tier2() -> dict[str, Any]:
                output = await _call_maybe_async(resolved_exec, dict(params))
                now = self._clock()
                req_id = str(uuid.uuid4())
                undo_deadline = now + self.tier2_undo_seconds

                db = self._session_factory()
                try:
                    row = ApprovalRequest(
                        id=req_id,
                        session_id=session_id,
                        user_id=user_id,
                        action_type=action_type,
                        action_params_json=json.dumps(params, sort_keys=True, default=str),
                        risk_tier=int(tier),
                        status="executed",
                        result_json=json.dumps(output, default=str),
                        undo_expires_at=undo_deadline,
                        created_at=now,
                        expires_at=undo_deadline,
                    )
                    db.add(row)
                    if effective_outbox:
                        enqueue_outbox_event(
                            db,
                            aggregate_type=action_type,
                            aggregate_id=req_id,
                            event_type=effective_outbox,
                            payload={"request_id": req_id, "user_id": user_id, "params": params, "result": output},
                            event_id=f"hitl:{req_id}",
                            clock=self._clock,
                        )
                    db.commit()
                except Exception:
                    db.rollback()
                    raise
                finally:
                    db.close()

                return {
                    "request_id": req_id,
                    "result": output,
                    "undo_expires_at": undo_deadline,
                }

            idem_res = await self._idempotency.execute_async(
                user_id=user_id,
                scope=f"hitl:{action_type}",
                payload={"session_id": session_id, "params": params},
                fn=_run_tier2,
                idempotency_key=idempotency_key,
            )
            data = idem_res.response
            return GateDecision(
                status="executed",
                risk_tier=int(tier),
                request_id=data["request_id"],
                result=data["result"],
                undo_expires_at=data["undo_expires_at"],
                message=(
                    f"Tier 2 action '{action_type}' executed. "
                    f"Undo available for {self.tier2_undo_seconds // 60} minutes."
                ),
            )

        # Tier 3: Hard Human Approval Required (does NOT execute yet)
        async def _create_tier3_pending() -> dict[str, Any]:
            now = self._clock()
            req_id = str(uuid.uuid4())
            expires_at = now + self.approval_ttl_seconds
            db = self._session_factory()
            try:
                row = ApprovalRequest(
                    id=req_id,
                    session_id=session_id,
                    user_id=user_id,
                    action_type=action_type,
                    action_params_json=json.dumps(params, sort_keys=True, default=str),
                    risk_tier=int(tier),
                    status="pending_approval",
                    created_at=now,
                    expires_at=expires_at,
                )
                db.add(row)
                db.commit()
            finally:
                db.close()
            return {"request_id": req_id, "expires_at": expires_at}

        idem_res = await self._idempotency.execute_async(
            user_id=user_id,
            scope=f"hitl_request:{action_type}",
            payload={"session_id": session_id, "params": params},
            fn=_create_tier3_pending,
            idempotency_key=idempotency_key,
        )
        data = idem_res.response
        return GateDecision(
            status="pending_approval",
            risk_tier=int(tier),
            request_id=data["request_id"],
            expires_at=data["expires_at"],
            message=(
                f"Tier 3 action '{action_type}' paused for human approval "
                f"(once approved, 10-minute undo window will remain available)."
            ),
        )

    async def approve(
        self,
        request_id: str,
        *,
        approver_id: str,
        execute_fn: Optional[ExecuteHandler] = None,
    ) -> GateDecision:
        """
        Approves a pending Tier 3 request, executes the underlying action idempotently,
        and opens the 10-minute (600s) post-approval undo window.
        """
        now = self._clock()
        db = self._session_factory()
        try:
            row = db.query(ApprovalRequest).filter(ApprovalRequest.id == request_id).first()
            if row is None:
                raise ApprovalNotFoundError(request_id)
            if row.status != "pending_approval":
                raise ApprovalStateError(f"Request '{request_id}' is '{row.status}', cannot approve.")
            if now > row.expires_at:
                row.status = "expired"
                db.commit()
                raise ApprovalExpiredError(request_id)

            action_type = row.action_type
            params = json.loads(row.action_params_json)
            risk_tier = int(row.risk_tier)
        finally:
            db.close()

        resolved_exec, _, reg_outbox, _ = self._resolve_handlers(action_type, execute_fn, None)
        if resolved_exec is None:
            raise ApprovalStateError(f"No execution handler registered for '{action_type}'.")

        async def _execute_once() -> dict[str, Any]:
            output = await _call_maybe_async(resolved_exec, dict(params))
            exec_now = self._clock()
            undo_deadline = exec_now + self.tier3_undo_seconds

            session = self._session_factory()
            try:
                rec = session.query(ApprovalRequest).filter(ApprovalRequest.id == request_id).first()
                if rec is None:
                    raise ApprovalNotFoundError(request_id)
                if rec.status != "pending_approval":
                    raise ApprovalStateError(f"Request '{request_id}' already '{rec.status}'.")
                rec.status = "executed"
                rec.approver_id = approver_id
                rec.approved_at = exec_now
                rec.undo_expires_at = undo_deadline
                rec.result_json = json.dumps(output, default=str)
                if reg_outbox:
                    enqueue_outbox_event(
                        session,
                        aggregate_type=action_type,
                        aggregate_id=request_id,
                        event_type=reg_outbox,
                        payload={
                            "request_id": request_id,
                            "approver_id": approver_id,
                            "params": params,
                            "result": output,
                        },
                        event_id=f"hitl-approve:{request_id}",
                        clock=self._clock,
                    )
                session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

            return {"result": output, "undo_expires_at": undo_deadline}

        idem_res = await self._idempotency.execute_async(
            user_id=approver_id,
            scope=f"hitl_approve:{request_id}",
            payload={"request_id": request_id},
            fn=_execute_once,
            idempotency_key=f"approve:{request_id}",
        )
        data = idem_res.response
        return GateDecision(
            status="executed",
            risk_tier=risk_tier,
            request_id=request_id,
            result=data["result"],
            undo_expires_at=data["undo_expires_at"],
            message=(
                f"Approved and executed '{action_type}'. "
                f"10-minute undo window active until {data['undo_expires_at']:.0f}."
            ),
        )

    async def reject(
        self,
        request_id: str,
        *,
        approver_id: str,
        reason: str = "Rejected by approver",
    ) -> GateDecision:
        now = self._clock()
        db = self._session_factory()
        try:
            row = db.query(ApprovalRequest).filter(ApprovalRequest.id == request_id).first()
            if row is None:
                raise ApprovalNotFoundError(request_id)
            if row.status != "pending_approval":
                raise ApprovalStateError(f"Request '{request_id}' is '{row.status}', cannot reject.")
            if now > row.expires_at:
                row.status = "expired"
                db.commit()
                raise ApprovalExpiredError(request_id)

            row.status = "rejected"
            row.approver_id = approver_id
            row.rejection_reason = reason[:500]
            risk_tier = int(row.risk_tier)
            db.commit()
        finally:
            db.close()

        return GateDecision(
            status="rejected",
            risk_tier=risk_tier,
            request_id=request_id,
            message=f"Request '{request_id}' rejected: {reason}",
        )

    async def undo(
        self,
        request_id: str,
        *,
        actor_id: str,
        allow_admin: bool = False,
        undo_fn: Optional[UndoHandler] = None,
    ) -> GateDecision:
        """
        Undoes an executed Tier 2 (5-min window) or Tier 3 (10-min post-approval window) action.
        """
        now = self._clock()
        db = self._session_factory()
        try:
            row = db.query(ApprovalRequest).filter(ApprovalRequest.id == request_id).first()
            if row is None:
                raise ApprovalNotFoundError(request_id)
            if not allow_admin and actor_id not in (row.user_id, row.approver_id):
                raise ApprovalForbiddenError("Not authorized to undo this request.")
            if row.status != "executed":
                raise ApprovalStateError(f"Request '{request_id}' is '{row.status}', cannot undo.")
            if row.undo_expires_at is None or now > row.undo_expires_at:
                raise UndoWindowExpiredError(request_id, int(row.risk_tier))

            action_type = row.action_type
            params = json.loads(row.action_params_json)
            prior_result = json.loads(row.result_json) if row.result_json else None
            risk_tier = int(row.risk_tier)
        finally:
            db.close()

        _, resolved_undo, _, undo_outbox = self._resolve_handlers(action_type, None, undo_fn)
        if resolved_undo is None:
            raise ApprovalStateError(f"No undo handler registered for '{action_type}'.")

        async def _undo_once() -> Any:
            undo_output = await _call_maybe_async(resolved_undo, dict(params), prior_result)
            undo_now = self._clock()
            session = self._session_factory()
            try:
                rec = session.query(ApprovalRequest).filter(ApprovalRequest.id == request_id).first()
                if rec is None:
                    raise ApprovalNotFoundError(request_id)
                rec.status = "undone"
                rec.undone_at = undo_now
                if undo_outbox:
                    enqueue_outbox_event(
                        session,
                        aggregate_type=action_type,
                        aggregate_id=request_id,
                        event_type=undo_outbox,
                        payload={
                            "request_id": request_id,
                            "actor_id": actor_id,
                            "params": params,
                            "prior_result": prior_result,
                            "undo_result": undo_output,
                        },
                        event_id=f"hitl-undo:{request_id}",
                        clock=self._clock,
                    )
                session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()
            return undo_output

        idem_res = await self._idempotency.execute_async(
            user_id=actor_id,
            scope=f"hitl_undo:{request_id}",
            payload={"request_id": request_id},
            fn=_undo_once,
            idempotency_key=f"undo:{request_id}",
        )
        return GateDecision(
            status="undone",
            risk_tier=risk_tier,
            request_id=request_id,
            result=idem_res.response,
            message=f"Action '{action_type}' undone successfully.",
        )

    def get_request(self, request_id: str) -> Optional[ApprovalRequest]:
        db = self._session_factory()
        try:
            row = db.query(ApprovalRequest).filter(ApprovalRequest.id == request_id).first()
            if row is not None:
                db.expunge(row)
            return row
        finally:
            db.close()

    def list_pending(self, user_id: Optional[str] = None) -> list[ApprovalRequest]:
        now = self._clock()
        db = self._session_factory()
        try:
            q = db.query(ApprovalRequest).filter(
                ApprovalRequest.status == "pending_approval",
                ApprovalRequest.expires_at > now,
            )
            if user_id is not None:
                q = q.filter(ApprovalRequest.user_id == user_id)
            rows = q.order_by(ApprovalRequest.created_at.asc()).all()
            for r in rows:
                db.expunge(r)
            return rows
        finally:
            db.close()

    def clear_all_sqlite(self) -> int:
        db = self._session_factory()
        try:
            deleted = db.query(ApprovalRequest).delete()
            db.commit()
            return int(deleted)
        finally:
            db.close()


def _get_or_create_default_approval_gate() -> ApprovalGate:
    """
    Ensures a single process-wide default ApprovalGate singleton even if modules
    import via both `services.hitl` and `campusops.services.hitl`.
    """
    existing = getattr(sys, "_campusops_default_approval_gate", None)
    if existing is None:
        existing = ApprovalGate()
        setattr(sys, "_campusops_default_approval_gate", existing)
    return existing


approval_gate = _get_or_create_default_approval_gate()
