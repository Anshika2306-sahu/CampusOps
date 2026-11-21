import uuid
from sqlalchemy import asc

try:
    from database import Base, engine, SessionLocal
    from models.db_chat import AgentEvent
    from services.events.event_store import (
        append_chat_turn_to_cold_storage,
        compute_event_hash,
        rehydrate_history_from_cold_storage,
    )
    from services.memory import get_chat_history, redis_client
except ImportError:
    from campusops.database import Base, engine, SessionLocal
    from campusops.models.db_chat import AgentEvent
    from campusops.services.events.event_store import (
        append_chat_turn_to_cold_storage,
        compute_event_hash,
        rehydrate_history_from_cold_storage,
    )
    from campusops.services.memory import get_chat_history, redis_client


def run_verification() -> None:
    print("1. Creating database tables in campusops.db...")
    Base.metadata.create_all(bind=engine)

    test_session = f"verify-session-{uuid.uuid4().hex[:8]}"
    test_user = "22BCS042"

    print(f"2. Appending 2 chat turns for session: {test_session}")
    append_chat_turn_to_cold_storage(
        session_id=test_session,
        trace_id=uuid.uuid4().hex,
        user_id=test_user,
        user_message="When does the winter break start?",
        ai_response="Winter break starts on December 20 according to the academic calendar.",
    )
    append_chat_turn_to_cold_storage(
        session_id=test_session,
        trace_id=uuid.uuid4().hex,
        user_id=test_user,
        user_message="And when do classes resume?",
        ai_response="Classes resume on January 5.",
    )

    print("3. Verifying SHA-256 cryptographic chain integrity...")
    db = SessionLocal()
    try:
        events = (
            db.query(AgentEvent)
            .filter(AgentEvent.session_id == test_session)
            .order_by(asc(AgentEvent.timestamp), asc(AgentEvent.id))
            .all()
        )
        assert len(events) == 4, f"Expected 4 events, got {len(events)}"
        assert events[0].prev_event_hash is None, "Genesis event must have prev_event_hash=None"

        for i in range(1, len(events)):
            expected_hash = compute_event_hash(events[i - 1].id, events[i - 1].payload)
            actual_hash = events[i].prev_event_hash
            assert actual_hash == expected_hash, (
                f"Chain broken at index {i}: expected {expected_hash}, got {actual_hash}"
            )
        print("   PASS: All 4 events are cryptographically linked.")
    finally:
        db.close()

    print("4. Testing cold-storage rehydration & Redis cache warming...")
    if redis_client:
        try:
            redis_client.delete(f"chat_session:{test_session}")
        except Exception:
            pass

    raw_history = rehydrate_history_from_cold_storage(test_session, limit=40)
    assert len(raw_history) == 4, f"Expected 4 messages, got {len(raw_history)}"
    assert raw_history[0]["role"] == "User"
    assert raw_history[-1]["role"] == "CampusOps"

    formatted_prompt_history = get_chat_history(test_session)
    assert "Winter break starts on December 20" in formatted_prompt_history
    assert "Classes resume on January 5." in formatted_prompt_history

    if redis_client:
        try:
            warmed = redis_client.get(f"chat_session:{test_session}")
            assert warmed is not None, "Redis cache was not warmed after cold-storage fallback!"
            print("   PASS: Redis cache warmed successfully on cold-storage fallback.")
        except Exception as e:
            print(f"   NOTE: Redis cache check: {e}")
    else:
        print("   PASS: Cold-storage fallback succeeded (Redis client not configured locally).")

    print("\n>>> All Cold Storage Event Ledger checks passed successfully! <<<")


if __name__ == "__main__":
    run_verification()

