import os
import json
import logging
from pathlib import Path
import redis
from dotenv import load_dotenv

try:
    from services.events.event_store import rehydrate_history_from_cold_storage
except ImportError:
    from campusops.services.events.event_store import rehydrate_history_from_cold_storage

load_dotenv()
logger = logging.getLogger(__name__)

REDIS_TTL_SECONDS = 3600
MAX_CACHED_MESSAGES = 40
EXTRACTION_PROMPT_PATH = Path("txt/fact_extraction_prompt.txt")

def load_extraction_prompt_template() -> str:
    """Loads fact extraction prompt template from txt/fact_extraction_prompt.txt with safe fallback."""
    if EXTRACTION_PROMPT_PATH.exists():
        return EXTRACTION_PROMPT_PATH.read_text(encoding="utf-8")
    return (
        "Extract critical domain facts:\n"
        "[EXISTING FACT SHEET]\n{existing_facts}\n\n"
        "[LATEST INTERACTION]\nUser: {user_message}\nCampusOps: {ai_response}\n\n"
        "Output concise bullet points."
    )

redis_url = os.getenv("REDIS_URL") or os.getenv("UPSTASH_REDIS_URL")
if not redis_url:
    logger.warning("REDIS_URL is missing in .env; falling back to cold storage only.")

# Initialize Redis client (works with any Cloud or Local Redis URL)
try:
    redis_client = (
        redis.Redis.from_url(redis_url, decode_responses=True) if redis_url else None
    )
except Exception as e:
    logger.error("Redis Connection Error: %s", e)
    redis_client = None


def get_chat_history(session_id: str) -> str:
    """
    Fetches both the structured factual scratchpad and the last 40 interactions.
    1. Checks Redis (Hot Cache).
    2. On Redis miss or Redis failure, rehydrates from SQLite/PostgreSQL (Cold Storage)
       and warms the Redis cache with a 1-hour TTL.
    """
    parts = []
    session_key = f"chat_session:{session_id}"

    # 1. Fetch persistent fact sheet / summary scratchpad from Redis (if available)
    if redis_client:
        try:
            facts = redis_client.get(f"{session_key}:facts")
            if facts and facts.strip() and facts.strip() != "None":
                parts.append(f"[CONVERSATION FACT SHEET & KEY CONTEXT]\n{facts.strip()}")
        except Exception as e:
            logger.warning("Failed to retrieve session facts from Redis: %s", e)

    # 2. Attempt Hot Cache lookup for recent chat messages
    messages: list[dict] = []
    if redis_client:
        try:
            history_json = redis_client.get(session_key)
            if history_json:
                messages = json.loads(history_json)
        except Exception as e:
            logger.warning("Redis read failed for %s: %s", session_key, e)

    # 3. Cache Miss Fallback -> Rehydrate from Cold Storage
    if not messages:
        messages = rehydrate_history_from_cold_storage(session_id, limit=MAX_CACHED_MESSAGES)
        # Cache Warming -> Repopulate Redis with 3600s TTL
        if messages and redis_client:
            try:
                redis_client.setex(session_key, REDIS_TTL_SECONDS, json.dumps(messages))
                logger.info("Redis cache warmed from cold storage for %s", session_key)
            except Exception as e:
                logger.warning("Redis cache warming failed for %s: %s", session_key, e)

    # 4. Format messages if any exist
    if messages:
        formatted_history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        parts.append(f"[RECENT CHAT HISTORY]\n{formatted_history}")

    if parts:
        return "\n\n" + "\n\n".join(parts) + "\n"
    return ""


def append_to_history(session_id: str, user_message: str, ai_response: str) -> None:
    """Appends new messages to the Redis session with a 1-hour expiration."""
    if not redis_client:
        return

    session_key = f"chat_session:{session_id}"
    try:
        history_json = redis_client.get(session_key)
        messages = json.loads(history_json) if history_json else []

        # Append the new conversation turn
        messages.append({"role": "User", "content": user_message})
        messages.append({"role": "CampusOps", "content": ai_response})

        # Retain the last 40 messages (20 back-and-forth turns)
        messages = messages[-MAX_CACHED_MESSAGES:]

        # Save back to Redis with a TTL of 3600 seconds (1 hour)
        redis_client.setex(session_key, REDIS_TTL_SECONDS, json.dumps(messages))
    except Exception as e:
        logger.warning("Failed to append history to Redis: %s", e)


async def update_facts_background(session_id: str, user_message: str, ai_response: str):
    """
    Asynchronously extracts and updates a structured bulleted fact sheet
    (policies, dates, user parameters, actionable steps) in Redis.
    Runs non-blockingly via FastAPI BackgroundTasks.
    """
    if not redis_client or not ai_response:
        return
    if (
        ai_response.startswith("AI Generation Error:")
        or ai_response.startswith("[CampusOps Safe Mode]")
        or ai_response.startswith("Guardrail Block:")
    ):
        return

    try:
        facts_key = f"chat_session:{session_id}:facts"
        existing_facts = redis_client.get(facts_key) or ""

        template = load_extraction_prompt_template()
        extraction_prompt = (
            template
            .replace("{existing_facts}", existing_facts if existing_facts else "None")
            .replace("{user_message}", user_message)
            .replace("{ai_response}", ai_response)
        )

        try:
            from services.llm import get_gemini_response
        except ImportError:
            from campusops.services.llm import get_gemini_response

        updated_facts = await get_gemini_response(extraction_prompt)

        if (
            updated_facts
            and not updated_facts.startswith("AI Generation Error:")
            and not updated_facts.startswith("[CampusOps Safe Mode]")
        ):
            clean_facts = updated_facts.strip()
            if clean_facts and clean_facts != "None":
                redis_client.setex(facts_key, REDIS_TTL_SECONDS, clean_facts[:1000])
    except Exception as e:
        logger.warning("Background fact extraction error for session %s: %s", session_id, e)
