import hashlib
import os
from datetime import datetime
from database import SessionLocal, engine, Base
from models.audit import AuditLog

# Ensure audit tables exist in the database upon startup
Base.metadata.create_all(bind=engine)

AUDIT_SALT = os.getenv("AUDIT_SALT", "campusops_default_salt_2026")

def generate_user_pseudonym(user_id: str) -> str:
    """
    Creates a deterministic, one-way salted SHA-256 hash.
    Protects user privacy while allowing abuse tracking and rate-limiting.
    """
    salted = f"{user_id}:{AUDIT_SALT}".encode("utf-8")
    return "anon_" + hashlib.sha256(salted).hexdigest()[:16]

def log_interaction_background(
    user_id: str,
    access_level: int,
    user_message: str,
    ai_response: str,
    process_time_ms: float,
    status: str = "SUCCESS"
):
    """
    Writes interaction details to the audit_logs database table in the background.
    Preserves privacy through salted pseudonymization.
    In cloud environments, this connects seamlessly to PostgreSQL via DATABASE_URL.
    """
    pseudonym = generate_user_pseudonym(user_id)
    db = SessionLocal()
    try:
        log_entry = AuditLog(
            timestamp=datetime.utcnow(),
            user_pseudonym=pseudonym,
            access_level=access_level,
            latency_ms=round(process_time_ms, 2),
            request_text=user_message,
            response_text=ai_response,
            status=status
        )
        db.add(log_entry)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Audit Logging Database Error: {e}")
    finally:
        db.close()
