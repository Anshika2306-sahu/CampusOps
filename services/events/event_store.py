import hashlib
import json
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from models.db_chat import AgentEvent # <--- Importing from the new file

async def append_event(db: AsyncSession, session_id: str, trace_id: str, user_id: str, event_type: str, payload: dict) -> AgentEvent:
    """
    Appends a new event to the immutable ledger.
    Cryptographically links to the previous event in the same session.
    """
    # Fetch the last event for this session to get its hash
    result = await db.execute(
        select(AgentEvent)
        .where(AgentEvent.session_id == session_id)
        .order_by(AgentEvent.timestamp.desc())
        .limit(1)
    )
    last_event = result.scalars().first()
    
    prev_hash = None
    if last_event:
        hash_input = f"{str(last_event.id)}{json.dumps(last_event.payload, sort_keys=True)}"
        prev_hash = hashlib.sha256(hash_input.encode()).hexdigest()

    new_event = AgentEvent(
        session_id=session_id,
        trace_id=trace_id,
        user_id=user_id,
        event_type=event_type,
        payload=payload,
        prev_event_hash=prev_hash
    )
    
    db.add(new_event)
    await db.commit()
    await db.refresh(new_event)
    
    return new_event

