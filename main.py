import jwt
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from pathlib import Path

from models.identity import ChatRequest, ChatResponse, AccessLevel
from services.rbac import verify_hierarchical_permission
from services.guardrails import check_semantic_boundaries
from services.llm import get_gemini_response  # <--- NEW IMPORT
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

# UPDATED PATH: Pointing to the new 'txt' folder
PROMPT_PATH = Path("txt/system_prompt.txt")

def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8") if PROMPT_PATH.exists() else "Rules missing!"

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest, 
    current_user: dict = Depends(get_current_user)
):
    user_id = current_user["user_id"]
    user_level = current_user["level"]
    
    # 1. RBAC Bouncer Check
    verify_hierarchical_permission(user_level, payload.requested_action)
    
    # 2. Guardrails Check (Pre-LLM Filter)
    check_semantic_boundaries(payload.message)
    
    # 3. Secure Sandbox Prompt Construction
    system_instructions = load_system_prompt()
    role_bounded_prompt = (
        f"{system_instructions}\n\n"
        f"[USER VERIFIED CONTEXT]\n"
        f"Verified ID: {user_id} | Verified Level: {user_level}\n\n"
        f"[USER INPUT START]\n{payload.message}\n[USER INPUT END]"
    )
    
    # 4. ACTUAL LLM CALL (Async)
    ai_reply = await get_gemini_response(role_bounded_prompt)
    
    return ChatResponse(
        session_id=payload.session_id,
        user_id=user_id,
        access_level=user_level,
        reply=ai_reply
    )
