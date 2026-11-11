import json
import time
from datetime import datetime
from pathlib import Path

# Ensure logs directory exists
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
AUDIT_FILE = LOG_DIR / "audit_trail.log"

def log_interaction_background(user_id: str, access_level: int, user_message: str, ai_response: str, process_time_ms: float):
    """
    Writes interaction details to an audit log file in the background.
    In a full production environment, this would push to Elasticsearch or AWS CloudWatch.
    """
    log_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "user_id": user_id,
        "access_level": access_level,
        "latency_ms": round(process_time_ms, 2),
        "request": user_message,
        "response": ai_response
    }
    
    # Append to the local log file
    with open(AUDIT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

