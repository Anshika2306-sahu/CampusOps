import os
import json
from pathlib import Path
import redis
from dotenv import load_dotenv

load_dotenv()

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

redis_url = os.getenv("REDIS_URL")
if not redis_url:
    print("WARNING: REDIS_URL is missing in .env!")

# Initialize Redis client (works with any Cloud or Local Redis URL)
try:
    redis_client = redis.Redis.from_url(redis_url, decode_responses=True)
except Exception as e:
    print(f"Redis Connection Error: {e}")
    redis_client = None

def get_chat_history(session_id: str) -> str:
    """
    Fetches both the structured factual scratchpad and the last 40 interactions
    from Redis to provide deep, long-context memory to the LLM.
    """
    if not redis_client:
        return ""
    
    parts = []
    
    # 1. Fetch persistent fact sheet / summary scratchpad (if available)
    try:
        facts = redis_client.get(f"chat_session:{session_id}:facts")
        if facts and facts.strip() and facts.strip() != "None":
            parts.append(f"[CONVERSATION FACT SHEET & KEY CONTEXT]\n{facts.strip()}")
    except Exception as e:
        print(f"Warning: Failed to retrieve session facts from Redis: {e}")
        
    # 2. Fetch recent raw interactions (up to last 40 messages = 20 turns)
    try:
        history_json = redis_client.get(f"chat_session:{session_id}")
        if history_json:
            messages = json.loads(history_json)
            if messages:
                formatted_history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
                parts.append(f"[RECENT CHAT HISTORY]\n{formatted_history}")
    except Exception as e:
        print(f"Warning: Failed to retrieve message history from Redis: {e}")
        
    if parts:
        return "\n\n" + "\n\n".join(parts) + "\n"
    return ""

def append_to_history(session_id: str, user_message: str, ai_response: str):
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
        messages = messages[-40:]
        
        # Save back to Redis with a TTL of 3600 seconds (1 hour)
        redis_client.setex(session_key, 3600, json.dumps(messages))
    except Exception as e:
        print(f"Warning: Failed to append history to Redis: {e}")

async def update_facts_background(session_id: str, user_message: str, ai_response: str):
    """
    Asynchronously extracts and updates a structured bulleted fact sheet
    (policies, dates, user parameters, actionable steps) in Redis.
    Runs non-blockingly via FastAPI BackgroundTasks.
    """
    if not redis_client or not ai_response:
        return
    if ai_response.startswith("AI Generation Error:") or ai_response.startswith("Guardrail Block:"):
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

        from services.llm import get_gemini_response
        updated_facts = await get_gemini_response(extraction_prompt)

        if updated_facts and not updated_facts.startswith("AI Generation Error:"):
            clean_facts = updated_facts.strip()
            if clean_facts and clean_facts != "None":
                # Save to Redis with same 1-hour TTL, capped to 1000 characters
                redis_client.setex(facts_key, 3600, clean_facts[:1000])
    except Exception as e:
        print(f"Warning: Background fact extraction error for session {session_id}: {e}")
