import time
import jwt
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from pathlib import Path

from models.identity import ChatRequest, ChatResponse, AccessLevel
from services.rbac import verify_hierarchical_permission
from services.guardrails import check_semantic_boundaries
from services.llm import get_gemini_response
from services.memory import get_chat_history, append_to_history, update_facts_background
from services.audit import log_interaction_background # <--- NEW IMPORT
from dependencies.auth import get_current_user, SECRET_KEY, ALGORITHM

app = FastAPI(title="CampusOps Gateway", version="0.2.0")

class LoginRequest(BaseModel):
    username: str
    password: str

@app.post("/api/v1/login")
async def login_endpoint(creds: LoginRequest):
    if creds.username == "hod" and creds.password == "admin123":
        payload = {"sub": "HOD_CS_01", "level": AccessLevel.LEVEL_1_EXEC.value}
        token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
        return {"access_token": token, "token_type": "bearer"}
    elif creds.username == "student" and creds.password == "std123":
        payload = {"sub": "22BCS042", "level": AccessLevel.LEVEL_3_USER.value}
        token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
        return {"access_token": token, "token_type": "bearer"}
    else:
        raise HTTPException(status_code=401, detail="Wrong Username or Password")

PROMPT_PATH = Path("txt/system_prompt.txt")

def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8") if PROMPT_PATH.exists() else "Rules missing!"

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest, 
    background_tasks: BackgroundTasks, # <--- INJECT BACKGROUND TASKS
    current_user: dict = Depends(get_current_user)
):
    start_time = time.time()
    user_id = current_user["user_id"]
    user_level = current_user["level"]
    
    # 1. Access Control (RBAC)
    verify_hierarchical_permission(user_level, payload.requested_action)
    
    # 2. Semantic Guardrails
    check_semantic_boundaries(payload.message)
    
    # 3. Retrieve Distributed Context (Redis Memory)
    chat_history = get_chat_history(payload.session_id)
    
    # 4. Construct Final Enterprise Prompt
    system_instructions = load_system_prompt()
    role_bounded_prompt = (
        f"{system_instructions}\n\n"
        f"[USER VERIFIED CONTEXT]\n"
        f"Verified ID: {user_id} | Verified Level: {user_level}\n\n"
        f"{chat_history}\n"
        f"[CURRENT USER INPUT START]\n{payload.message}\n[CURRENT USER INPUT END]"
    )
    
    # 5. Call LLM API (Gemini)
    ai_reply = await get_gemini_response(role_bounded_prompt)
    
    # 6. Save State asynchronously to Redis
    append_to_history(payload.session_id, payload.message, ai_reply)
    
    process_time_ms = (time.time() - start_time) * 1000
    
    # 7. Add Audit Logging to Background Queue (Executes AFTER returning response)
    background_tasks.add_task(
        log_interaction_background,
        user_id=user_id,
        access_level=user_level,
        user_message=payload.message,
        ai_response=ai_reply,
        process_time_ms=process_time_ms
    )
    
    # 8. Asynchronously Extract and Update Domain Facts Scratchpad
    background_tasks.add_task(
        update_facts_background,
        session_id=payload.session_id,
        user_message=payload.message,
        ai_response=ai_reply
    )
    
    return ChatResponse(
        session_id=payload.session_id,
        user_id=user_id,
        access_level=user_level,
        reply=ai_reply
    )
