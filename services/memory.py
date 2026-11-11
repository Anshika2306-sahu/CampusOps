import os
import json
import redis
from dotenv import load_dotenv

load_dotenv()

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
    """Fetches the last 10 interactions from Redis to maintain stateless memory."""
    if not redis_client:
        return ""
    
    history_json = redis_client.get(f"chat_session:{session_id}")
    if history_json:
        messages = json.loads(history_json)
        formatted_history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        return f"\n[PREVIOUS CHAT HISTORY]\n{formatted_history}\n"
    return ""

def append_to_history(session_id: str, user_message: str, ai_response: str):
    """Appends new messages to the Redis session with a 1-hour expiration."""
    if not redis_client:
        return
        
    session_key = f"chat_session:{session_id}"
    history_json = redis_client.get(session_key)
    
    messages = json.loads(history_json) if history_json else []
        
    # Append the new conversation turn
    messages.append({"role": "User", "content": user_message})
    messages.append({"role": "CampusOps", "content": ai_response})
    
    # Keep only the last 10 messages to optimize LLM token limits and latency
    messages = messages[-10:]
    
    # Save back to Redis with a TTL of 3600 seconds (1 hour)
    redis_client.setex(session_key, 3600, json.dumps(messages))

