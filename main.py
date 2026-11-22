import time
import uuid
from pathlib import Path
from typing import Generator

import jwt
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, status
from pydantic import BaseModel
from sqlalchemy.orm import Session, joinedload

try:
    from database import Base, engine, SessionLocal
    import models.db_models  # noqa: F401 - Registers User, RolePermission with Base.metadata
    import models.db_chat    # noqa: F401 - Registers AgentEvent with Base.metadata
    import models.audit      # noqa: F401 - Registers AuditLog with Base.metadata
    from models.db_models import User
    from models.identity import ChatRequest, ChatResponse
    from services.rbac import verify_hierarchical_permission
    from services.guardrails import check_semantic_boundaries
    from services.llm import get_gemini_response
    from services.memory import get_chat_history, append_to_history, update_facts_background
    from services.audit import log_interaction_background
    from services.events.event_store import append_chat_turn_to_cold_storage
    from services.security import verify_password
    from services.seed_db import seed_initial_users_and_roles
    from dependencies.auth import get_current_user, SECRET_KEY, ALGORITHM
except ImportError:
    from campusops.database import Base, engine, SessionLocal
    import campusops.models.db_models  # noqa: F401
    import campusops.models.db_chat    # noqa: F401
    import campusops.models.audit      # noqa: F401
    from campusops.models.db_models import User
    from campusops.models.identity import ChatRequest, ChatResponse
    from campusops.services.rbac import verify_hierarchical_permission
    from campusops.services.guardrails import check_semantic_boundaries
    from campusops.services.llm import get_gemini_response
    from campusops.services.memory import get_chat_history, append_to_history, update_facts_background
    from campusops.services.audit import log_interaction_background
    from campusops.services.events.event_store import append_chat_turn_to_cold_storage
    from campusops.services.security import verify_password
    from campusops.services.seed_db import seed_initial_users_and_roles
    from campusops.dependencies.auth import get_current_user, SECRET_KEY, ALGORITHM


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Ensure tables exist and default roles/users are seeded on startup
Base.metadata.create_all(bind=engine)
seed_initial_users_and_roles()

app = FastAPI(title="CampusOps Gateway", version="0.4.0")


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/v1/login")
def login_endpoint(creds: LoginRequest, db: Session = Depends(get_db)):
    # 1. Lookup user by username (eagerly load role in one query)
    user = (
        db.query(User)
        .options(joinedload(User.role))
        .filter(User.username == creds.username)
        .first()
    )

    # 2. Reject if user not found or inactive
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    # 3. Reject if password is wrong (constant-time comparison)
    if not verify_password(creds.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    # 4. Reject if no role assigned
    if not user.role:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User has no assigned role",
        )

    # 5. Issue JWT token
    payload = {
        "sub": user.username,
        "level": user.role.access_level,
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return {"access_token": token, "token_type": "bearer"}


PROMPT_PATH = Path("txt/system_prompt.txt")


def load_system_prompt() -> str:
    if PROMPT_PATH.exists():
        return PROMPT_PATH.read_text(encoding="utf-8")
    fallback_path = Path(__file__).resolve().parent / "txt" / "system_prompt.txt"
    if fallback_path.exists():
        return fallback_path.read_text(encoding="utf-8")
    return "Rules missing!"


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user),
):
    start_time = time.time()
    trace_id = uuid.uuid4().hex
    user_id = current_user["user_id"]
    user_level = current_user["level"]

    # 1. Access Control (RBAC)
    verify_hierarchical_permission(user_level, payload.requested_action)

    # 2. Semantic Guardrails
    check_semantic_boundaries(payload.message)

    # 3. Retrieve Distributed Context (Redis Hot Cache -> Cold Storage Fallback)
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

    # 6. Save State to Hot Memory (Redis)
    append_to_history(payload.session_id, payload.message, ai_reply)

    process_time_ms = (time.time() - start_time) * 1000

    # 7. Non-blocking Cold Storage Event Ledger (SHA-256 chain)
    background_tasks.add_task(
        append_chat_turn_to_cold_storage,
        session_id=payload.session_id,
        trace_id=trace_id,
        user_id=user_id,
        user_message=payload.message,
        ai_response=ai_reply,
    )

    # 8. Audit Logging (Background)
    background_tasks.add_task(
        log_interaction_background,
        user_id=user_id,
        access_level=user_level,
        user_message=payload.message,
        ai_response=ai_reply,
        process_time_ms=process_time_ms,
    )

    # 9. Asynchronously Extract and Update Domain Facts Scratchpad
    background_tasks.add_task(
        update_facts_background,
        session_id=payload.session_id,
        user_message=payload.message,
        ai_response=ai_reply,
    )

    return ChatResponse(
        session_id=payload.session_id,
        user_id=user_id,
        access_level=user_level,
        reply=ai_reply,
    )
