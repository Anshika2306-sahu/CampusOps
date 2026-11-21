from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime
from database import Base

class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    user_pseudonym = Column(String(64), nullable=False, index=True) # anon_... (Salted hash)
    access_level = Column(Integer, nullable=False)                  # 1=Exec, 2=Staff, 3=Student
    latency_ms = Column(Float, nullable=False)                      # Model & processing latency
    request_text = Column(Text, nullable=False)                     # User query
    response_text = Column(Text, nullable=False)                    # AI reply
    status = Column(String(32), default="SUCCESS", nullable=False)  # SUCCESS, GUARDRAIL_BLOCKED, etc.

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "user_pseudonym": self.user_pseudonym,
            "access_level": self.access_level,
            "latency_ms": self.latency_ms,
            "request": self.request_text,
            "response": self.response_text,
            "status": self.status
        }

