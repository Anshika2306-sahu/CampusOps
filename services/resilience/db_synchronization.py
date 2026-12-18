"""
Step 10 — Problem 2: Transactional Outbox & DB Synchronization Worker.

Solves the Dual-Write problem between our local ACID database (`campusops.db`)
and external systems (e.g., College ERP `acad.in`, email/notification relays):

1. Same-Transaction Enqueue (`enqueue_outbox_event`):
   Adds an `OutboxEvent` row into the caller's open SQLAlchemy `Session` WITHOUT
   committing independently. Either both the business record and the outbox event
   commit together, or both roll back together.
2. Background Synchronization Worker (`OutboxRelay` / `run_outbox_worker_once`):
   Polls due `pending` events, claims them atomically (`pending` -> `processing`),
   dispatches to the registered sync handler, and applies exponential backoff on
   transient outages (`2s -> 4s -> 8s...`), moving permanently failing events to
   `dead_letter` after `max_retries`.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from sqlalchemy.orm import Session, sessionmaker

if __package__ and __package__.startswith("campusops."):
    from campusops.database import SessionLocal
    from campusops.models.resilience import OutboxEvent
else:
    try:
        from database import SessionLocal
        from models.resilience import OutboxEvent
    except ImportError:
        from campusops.database import SessionLocal
        from campusops.models.resilience import OutboxEvent

logger = logging.getLogger(__name__)

OutboxHandler = Callable[[OutboxEvent, dict[str, Any]], Awaitable[Any] | Any]

DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_BACKOFF_SECONDS = 2.0
DEFAULT_MAX_BACKOFF_SECONDS = 60.0


@dataclass(frozen=True)
class OutboxDispatchResult:
    """Summary of one background synchronization pass."""

    picked: int
    sent: int
    retried: int
    dead_lettered: int


def enqueue_outbox_event(
    db: Session,
    *,
    aggregate_type: str,
    aggregate_id: str,
    event_type: str,
    payload: dict[str, Any],
    event_id: Optional[str] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    available_at: Optional[float] = None,
    clock: Optional[Callable[[], float]] = None,
) -> OutboxEvent:
    """
    Stages an `OutboxEvent` inside the caller's active DB transaction.
    Caller must commit `db` so business state and outbox event stay atomic.
    """
    now = (clock or time.time)()
    resolved_event_id = (event_id or uuid.uuid4().hex).strip()
    event = OutboxEvent(
        event_id=resolved_event_id,
        aggregate_type=aggregate_type.strip(),
        aggregate_id=str(aggregate_id).strip(),
        event_type=event_type.strip(),
        payload_json=json.dumps(payload, sort_keys=True, default=str),
        status="pending",
        retry_count=0,
        max_retries=max(1, int(max_retries)),
        next_retry_at=now if available_at is None else float(available_at),
        last_error=None,
        created_at=now,
        sent_at=None,
    )
    db.add(event)
    return event


class OutboxRelay:
    """
    Background worker that relays `outbox_events` to external systems
    (ERP, notifications) with atomic claiming, exponential backoff, and
    dead-letter handling.
    """

    def __init__(
        self,
        *,
        session_factory: sessionmaker = SessionLocal,
        clock: Optional[Callable[[], float]] = None,
        base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
        max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    ) -> None:
        self._session_factory = session_factory
        self._clock = clock or time.time
        self._base_backoff_seconds = float(base_backoff_seconds)
        self._max_backoff_seconds = float(max_backoff_seconds)
        self._handlers: dict[str, OutboxHandler] = {}
        self._claim_lock = threading.Lock()
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event: Optional[asyncio.Event] = None

    def register_handler(self, event_type: str, handler: OutboxHandler) -> None:
        """Registers a sync or async handler for a given `event_type`."""
        self._handlers[event_type.strip()] = handler

    def unregister_handler(self, event_type: str) -> None:
        self._handlers.pop(event_type.strip(), None)

    def compute_backoff_seconds(self, retry_count: int) -> float:
        """Exponential backoff: base * 2^(retry_count - 1), capped at max_backoff."""
        exponent = max(0, int(retry_count) - 1)
        delay = self._base_backoff_seconds * (2**exponent)
        return float(min(self._max_backoff_seconds, delay))

    def _claim_due_events(self, batch_size: int) -> list[tuple[str, str, dict[str, Any]]]:
        """
        Atomically selects due `pending` events and marks them `processing`
        so concurrent workers cannot pick up the same event.
        """
        now = self._clock()
        claimed: list[tuple[str, str, dict[str, Any]]] = []
        with self._claim_lock:
            db = self._session_factory()
            try:
                rows = (
                    db.query(OutboxEvent)
                    .filter(
                        OutboxEvent.status == "pending",
                        OutboxEvent.next_retry_at <= now,
                    )
                    .order_by(OutboxEvent.created_at.asc())
                    .limit(batch_size)
                    .all()
                )
                for row in rows:
                    updated = (
                        db.query(OutboxEvent)
                        .filter(
                            OutboxEvent.id == row.id,
                            OutboxEvent.status == "pending",
                        )
                        .update({"status": "processing"}, synchronize_session=False)
                    )
                    if updated:
                        claimed.append(
                            (row.id, row.event_type, json.loads(row.payload_json))
                        )
                db.commit()
            finally:
                db.close()
        return claimed

    def _mark_sent(self, row_id: str) -> None:
        now = self._clock()
        db = self._session_factory()
        try:
            row = db.query(OutboxEvent).filter(OutboxEvent.id == row_id).first()
            if row is not None:
                row.status = "sent"
                row.sent_at = now
                row.last_error = None
                db.commit()
        finally:
            db.close()

    def _mark_failed(self, row_id: str, error_message: str) -> str:
        """
        Updates retry metadata after a failed delivery.
        Returns resulting status: `"pending"` (scheduled for retry) or `"dead_letter"`.
        """
        now = self._clock()
        db = self._session_factory()
        try:
            row = db.query(OutboxEvent).filter(OutboxEvent.id == row_id).first()
            if row is None:
                return "missing"

            row.retry_count += 1
            row.last_error = error_message[:2000]
            if row.retry_count >= row.max_retries:
                row.status = "dead_letter"
            else:
                delay = self.compute_backoff_seconds(row.retry_count)
                row.status = "pending"
                row.next_retry_at = now + delay
            db.commit()
            return row.status
        finally:
            db.close()

    async def process_due_events(self, batch_size: int = 20) -> OutboxDispatchResult:
        """
        Background worker pass: picks due outbox events, dispatches each to its
        handler, and updates status / backoff / dead-letter state.
        """
        claimed = self._claim_due_events(batch_size)
        sent = 0
        retried = 0
        dead_lettered = 0

        for row_id, event_type, payload in claimed:
            handler = self._handlers.get(event_type)
            if handler is None:
                next_status = self._mark_failed(
                    row_id, f"No outbox handler registered for event_type='{event_type}'."
                )
                if next_status == "dead_letter":
                    dead_lettered += 1
                else:
                    retried += 1
                continue

            # Load detached snapshot of event metadata for the handler
            db = self._session_factory()
            try:
                event_obj = db.query(OutboxEvent).filter(OutboxEvent.id == row_id).first()
                if event_obj is None:
                    continue
                db.expunge(event_obj)
            finally:
                db.close()

            try:
                maybe_awaitable = handler(event_obj, dict(payload))
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
                self._mark_sent(row_id)
                sent += 1
            except Exception as exc:
                logger.warning(
                    "Outbox dispatch failed for event_id=%s (%s): %s",
                    event_obj.event_id,
                    event_type,
                    exc,
                )
                next_status = self._mark_failed(row_id, str(exc))
                if next_status == "dead_letter":
                    dead_lettered += 1
                else:
                    retried += 1

        return OutboxDispatchResult(
            picked=len(claimed),
            sent=sent,
            retried=retried,
            dead_lettered=dead_lettered,
        )

    async def start_background_loop(self, poll_interval_seconds: float = 2.0) -> None:
        """Starts a non-blocking asyncio worker loop inside the FastAPI event loop."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()

        async def _worker_loop() -> None:
            assert self._stop_event is not None
            while not self._stop_event.is_set():
                try:
                    await self.process_due_events()
                except Exception as exc:
                    logger.error("Outbox background worker loop error: %s", exc)
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(), timeout=poll_interval_seconds
                    )
                except asyncio.TimeoutError:
                    continue

        self._task = asyncio.create_task(_worker_loop())

    async def stop_background_loop(self) -> None:
        """Gracefully stops the background worker loop."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=3.0)
            except asyncio.TimeoutError:
                self._task.cancel()
            finally:
                self._task = None

    def list_events(self, status: Optional[str] = None) -> list[OutboxEvent]:
        db = self._session_factory()
        try:
            q = db.query(OutboxEvent)
            if status:
                q = q.filter(OutboxEvent.status == status)
            rows = q.order_by(OutboxEvent.created_at.asc()).all()
            for r in rows:
                db.expunge(r)
            return rows
        finally:
            db.close()

    def requeue_dead_letter(self, event_id: str) -> bool:
        """Manually resets a dead-lettered event back to `pending` for replay."""
        now = self._clock()
        db = self._session_factory()
        try:
            row = (
                db.query(OutboxEvent)
                .filter(
                    OutboxEvent.event_id == event_id,
                    OutboxEvent.status == "dead_letter",
                )
                .first()
            )
            if row is None:
                return False
            row.status = "pending"
            row.retry_count = 0
            row.next_retry_at = now
            row.last_error = None
            db.commit()
            return True
        finally:
            db.close()

    def clear_all_sqlite(self) -> int:
        """Utility for clean test isolation."""
        db = self._session_factory()
        try:
            deleted = db.query(OutboxEvent).delete()
            db.commit()
            return int(deleted)
        finally:
            db.close()


outbox_relay = OutboxRelay()


async def run_outbox_worker_once(
    relay: Optional[OutboxRelay] = None,
    batch_size: int = 20,
) -> OutboxDispatchResult:
    """Convenience worker function to execute a single synchronization sweep."""
    target = relay or outbox_relay
    return await target.process_due_events(batch_size=batch_size)
