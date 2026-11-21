import uuid
from sqlalchemy import Column, String, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from database import Base

class AgentEvent(Base):
    __tablename__ = "agent_events"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String(100), nullable=False, index=True) # Groups a single conversation
    trace_id = Column(String(100), nullable=False, index=True)   # W3C Trace ID for OpenTelemetry
    
    # Foreign key string reference to the users table in db_models.py
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    
    event_type = Column(String(50), nullable=False) # e.g., USER_PROMPT_RECEIVED, LLM_REPLY_EMITTED
    payload = Column(JSONB, nullable=False)         # Stores the actual chat text or tool JSON
    
    prev_event_hash = Column(String(64), nullable=True) # SHA-256 hash of the previous event for SOC2 ledger compliance
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), index=True)

    # Relationship to user
    user = relationship("User", backref="events")

