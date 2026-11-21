import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone, timedelta
from sqlalchemy import desc

try:
    from database import SessionLocal
    from models.db_chat import AgentEvent
except ImportError:
    from campusops.database import SessionLocal
    from campusops.models.db_chat import AgentEvent

logger = logging.getLogger(__name__)


def compute_event_hash(event_id: str, payload: dict) -> str:
    """
    Computes a deterministic SHA-256 hash over an event's ID and canonical JSON payload.
    """
    canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    raw = f"{event_id}{canonical_payload}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def append_chat_turn_to_cold_storage(
    session_id: str,
    trace_id: str,
    user_id: str,
    user_message: str,
    ai_response: str,
) -> None:
    """
    Appends a linked USER_MESSAGE -> AI_RESPONSE turn to the immutable event ledger.
    Designed to execute inside FastAPI BackgroundTasks (non-blocking).
    """
    db = SessionLocal()
    try:
        # Fetch the most recent event in this session to continue the hash chain
        last_event = (
            db.query(AgentEvent)
            .filter(AgentEvent.session_id == session_id)
            .order_by(desc(AgentEvent.timestamp), desc(AgentEvent.id))
            .first()
        )

        prev_hash = (
            compute_event_hash(last_event.id, last_event.payload)
            if last_event
            else None
        )

        now = datetime.now(timezone.utc)

        # 1. Construct USER_MESSAGE event
        user_event_id = str(uuid.uuid4())
        user_payload = {
            "role": "User",
            "content": user_message,
        }
        user_event = AgentEvent(
            id=user_event_id,
            session_id=session_id,
            trace_id=trace_id,
            user_id=user_id,
            event_type="USER_MESSAGE",
            payload=user_payload,
            prev_event_hash=prev_hash,
            timestamp=now,
        )

        # 2. Construct AI_RESPONSE event chained directly to the USER_MESSAGE event
        ai_event_id = str(uuid.uuid4())
        ai_payload = {
            "role": "CampusOps",
            "content": ai_response,
        }
        ai_event = AgentEvent(
            id=ai_event_id,
            session_id=session_id,
            trace_id=trace_id,
            user_id=user_id,
            event_type="AI_RESPONSE",
            payload=ai_payload,
            prev_event_hash=compute_event_hash(user_event_id, user_payload),
            # +1 microsecond guarantees strict chronological ordering within the same turn
            timestamp=now + timedelta(microseconds=1),
        )

        db.add_all([user_event, ai_event])
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Failed to append chat turn to cold storage | session_id=%s trace_id=%s error=%s",
            session_id,
            trace_id,
            exc,
        )
    finally:
        db.close()


def rehydrate_history_from_cold_storage(
    session_id: str,
    limit: int = 40,
) -> list[dict]:
    """
    Fetches the last `limit` chat messages (USER_MESSAGE / AI_RESPONSE) for a session
    in chronological order. Used as a fallback when Redis cache misses or expires.
    """
    db = SessionLocal()
    try:
        events = (
            db.query(AgentEvent)
            .filter(
                AgentEvent.session_id == session_id,
                AgentEvent.event_type.in_(["USER_MESSAGE", "AI_RESPONSE"]),
            )
            .order_by(desc(AgentEvent.timestamp), desc(AgentEvent.id))
            .limit(limit)
            .all()
        )

        # Reverse so messages are in chronological order (oldest -> newest)
        events.reverse()

        history: list[dict] = []
        for event in events:
            payload = event.payload or {}
            role = payload.get("role", "User" if event.event_type == "USER_MESSAGE" else "CampusOps")
            content = payload.get("content", "")
            history.append({"role": role, "content": content})

        return history
    except Exception as exc:
        logger.exception(
            "Failed to rehydrate history from cold storage | session_id=%s error=%s",
            session_id,
            exc,
        )
        return []
    finally:
        db.close()
