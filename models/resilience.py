import uuid
from sqlalchemy import Column, Float, Integer, String, Text

if __package__ and __package__.startswith("campusops."):
    from campusops.database import Base
else:
    try:
        from database import Base
    except ImportError:
        from campusops.database import Base


class IdempotencyRecord(Base):
    """
    Persistent fallback & audit store for idempotent write requests/tools.
    Ensures atomic lock acquisition via `scoped_key` primary key even without Redis.
    """

    __tablename__ = "idempotency_keys"
    __table_args__ = {"extend_existing": True}

    scoped_key = Column(String(255), primary_key=True, nullable=False)
    user_id = Column(String(100), nullable=False, index=True)
    scope = Column(String(100), nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    request_hash = Column(String(64), nullable=False)
    status = Column(String(20), nullable=False)  # "in_progress" | "completed"
    response_json = Column(Text, nullable=True)
    status_code = Column(Integer, default=200, nullable=False)
    created_at = Column(Float, nullable=False)
    expires_at = Column(Float, nullable=False, index=True)

    def __repr__(self) -> str:
        return (
            f"<IdempotencyRecord(scoped_key={self.scoped_key!r}, "
            f"status={self.status!r}, expires_at={self.expires_at!r})>"
        )


class OutboxEvent(Base):
    """
    Transactional Outbox table (`outbox_events`).
    Written inside the same ACID transaction as the primary business record so
    external ERP/notification sync is guaranteed even across outages.
    """

    __tablename__ = "outbox_events"
    __table_args__ = {"extend_existing": True}

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        nullable=False,
    )
    event_id = Column(String(64), unique=True, nullable=False, index=True)
    aggregate_type = Column(String(80), nullable=False)
    aggregate_id = Column(String(100), nullable=False, index=True)
    event_type = Column(String(100), nullable=False, index=True)
    payload_json = Column(Text, nullable=False)
    status = Column(
        String(20), nullable=False, default="pending", index=True
    )  # "pending" | "processing" | "sent" | "dead_letter"
    retry_count = Column(Integer, nullable=False, default=0)
    max_retries = Column(Integer, nullable=False, default=5)
    next_retry_at = Column(Float, nullable=False, index=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(Float, nullable=False)
    sent_at = Column(Float, nullable=True)

    def __repr__(self) -> str:
        return (
            f"<OutboxEvent(event_id={self.event_id!r}, event_type={self.event_type!r}, "
            f"status={self.status!r}, retry_count={self.retry_count!r})>"
        )


class SagaExecution(Base):
    """
    Persistent Saga execution diary (`saga_executions`).
    Tracks forward progress and reverse compensating steps so multi-step
    workflows recover cleanly even across process crashes.
    """

    __tablename__ = "saga_executions"
    __table_args__ = {"extend_existing": True}

    saga_id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        nullable=False,
    )
    saga_type = Column(String(80), nullable=False, index=True)
    user_id = Column(String(100), nullable=False, index=True)
    current_step = Column(Integer, nullable=False, default=0)
    status = Column(
        String(30), nullable=False, default="running", index=True
    )  # "running" | "completed" | "compensating" | "rolled_back" | "compensation_failed"
    context_json = Column(Text, nullable=False, default="{}")
    step_results_json = Column(Text, nullable=False, default="{}")
    compensated_steps_json = Column(Text, nullable=False, default="[]")
    error_message = Column(Text, nullable=True)
    created_at = Column(Float, nullable=False)
    completed_at = Column(Float, nullable=True)

    def __repr__(self) -> str:
        return (
            f"<SagaExecution(saga_id={self.saga_id!r}, saga_type={self.saga_type!r}, "
            f"status={self.status!r}, current_step={self.current_step!r})>"
        )


class ApprovalRequest(Base):
    """
    HITL Approval & Undo Tracking (`approval_requests`).
    - Tier 2 (Reversible Write): executed immediately with a 5-min (300s) undo window.
    - Tier 3 (Hard Approval): paused as `pending_approval` (24h expiry) until approved;
      once approved and executed, carries a 10-min (600s) post-approval undo window.
    """

    __tablename__ = "approval_requests"
    __table_args__ = {"extend_existing": True}

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        nullable=False,
    )
    session_id = Column(String(100), nullable=False, index=True)
    user_id = Column(String(100), nullable=False, index=True)
    action_type = Column(String(100), nullable=False, index=True)
    action_params_json = Column(Text, nullable=False, default="{}")
    risk_tier = Column(Integer, nullable=False)
    status = Column(
        String(30), nullable=False, index=True
    )  # "pending_approval" | "executed" | "undone" | "rejected" | "expired"
    approver_id = Column(String(100), nullable=True)
    rejection_reason = Column(Text, nullable=True)
    result_json = Column(Text, nullable=True)
    undo_expires_at = Column(Float, nullable=True)
    created_at = Column(Float, nullable=False)
    approved_at = Column(Float, nullable=True)
    undone_at = Column(Float, nullable=True)
    expires_at = Column(Float, nullable=False, index=True)

    def __repr__(self) -> str:
        return (
            f"<ApprovalRequest(id={self.id!r}, action_type={self.action_type!r}, "
            f"risk_tier={self.risk_tier!r}, status={self.status!r})>"
        )
