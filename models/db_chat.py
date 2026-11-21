import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, DateTime, JSON, Index
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

try:
    from database import Base
except ImportError:
    from campusops.database import Base


class AgentEvent(Base):
    """
    Tamper-evident, append-only Cold Storage Event Ledger for CampusOps.
    Each event cryptographically links to the previous event in the same session
    via SHA-256(prev_id + canonical_prev_payload).
    """
    __tablename__ = "agent_events"

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
        nullable=False,
    )
    session_id = Column(String(100), nullable=False, index=True)
    trace_id = Column(String(100), nullable=False, index=True)
    user_id = Column(String(100), nullable=False, index=True)
    event_type = Column(String(50), nullable=False)  # e.g., USER_MESSAGE, AI_RESPONSE, TOOL_CALL
    payload = Column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=False,
    )
    prev_event_hash = Column(String(64), nullable=True)
    timestamp = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    __table_args__ = (
        Index("ix_agent_events_session_timestamp", "session_id", "timestamp"),
    )

    def __repr__(self) -> str:
        return (
            f"<AgentEvent(id={self.id!r}, session_id={self.session_id!r}, "
            f"event_type={self.event_type!r}, timestamp={self.timestamp!r})>"
        )
