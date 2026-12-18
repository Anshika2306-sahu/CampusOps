import re
import time
import uuid
from pathlib import Path
from typing import Generator

import jwt
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, status, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session, joinedload

try:
    from database import Base, engine, SessionLocal
    import models.db_models  # noqa: F401
    import models.db_chat    # noqa: F401
    import models.audit      # noqa: F401
    import models.resilience # noqa: F401
    from models.db_models import User
    from models.identity import ChatRequest, ChatResponse, AccessLevel
    from services.rbac import verify_hierarchical_permission
    from services.guardrails import check_semantic_boundaries
    from services.llm import get_gemini_response
    from services.memory import get_chat_history, append_to_history, update_facts_background
    from services.audit import log_interaction_background
    from services.events.event_store import append_chat_turn_to_cold_storage
    from services.security import (
        canary_engine,
        presidio_vault,
        scan_document_for_indirect_injection,
        verify_password,
    )
    from services.seed_db import seed_initial_users_and_roles
    from services.rag.vector_store import vector_store, format_rag_context
    from services.rag.seed_documents import seed_knowledge_base
    from services.rag.document_parser import extract_text_from_file
    from dependencies.auth import get_current_user, SECRET_KEY, ALGORITHM
except ImportError:
    from campusops.database import Base, engine, SessionLocal
    import campusops.models.db_models  # noqa: F401
    import campusops.models.db_chat    # noqa: F401
    import campusops.models.audit      # noqa: F401
    import campusops.models.resilience # noqa: F401
    from campusops.models.db_models import User
    from campusops.models.identity import ChatRequest, ChatResponse, AccessLevel
    from campusops.services.rbac import verify_hierarchical_permission
    from campusops.services.guardrails import check_semantic_boundaries
    from campusops.services.llm import get_gemini_response
    from campusops.services.memory import get_chat_history, append_to_history, update_facts_background
    from campusops.services.audit import log_interaction_background
    from campusops.services.events.event_store import append_chat_turn_to_cold_storage
    from campusops.services.security import (
        canary_engine,
        presidio_vault,
        scan_document_for_indirect_injection,
        verify_password,
    )
    from campusops.services.seed_db import seed_initial_users_and_roles
    from campusops.services.rag.vector_store import vector_store, format_rag_context
    from campusops.services.rag.seed_documents import seed_knowledge_base
    from campusops.services.rag.document_parser import extract_text_from_file
    from campusops.dependencies.auth import get_current_user, SECRET_KEY, ALGORITHM


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Initialize database tables, seed default accounts and university knowledge base on startup
Base.metadata.create_all(bind=engine)
seed_initial_users_and_roles()
seed_knowledge_base()

app = FastAPI(title="CampusOps Gateway", version="0.5.0")

if __package__ == "campusops":
    from campusops.api.v1.chat_stream import router as chat_stream_router
    from campusops.api.v1.approvals import router as approvals_router
else:
    try:
        from api.v1.chat_stream import router as chat_stream_router
        from api.v1.approvals import router as approvals_router
    except ImportError:
        from campusops.api.v1.chat_stream import router as chat_stream_router
        from campusops.api.v1.approvals import router as approvals_router

try:
    from mcp_servers.student_erp.service import get_erp_public_info
    import mcp_servers.student_erp.server  # noqa: F401 - registers HITL ERP write handlers
except ImportError:
    import sys as _sys
    _root_dir = Path(__file__).resolve().parent.parent
    if str(_root_dir) not in _sys.path:
        _sys.path.insert(0, str(_root_dir))
    from mcp_servers.student_erp.service import get_erp_public_info
    import mcp_servers.student_erp.server  # noqa: F401 - registers HITL ERP write handlers

app.include_router(chat_stream_router)
app.include_router(approvals_router)


@app.get("/", response_class=HTMLResponse)
def root_console_ui():
    """
    Lightweight Step 8 Console UI so the dummy ERP website (e.g. acad.in)
    and live SSE chat stream are visible on screen without crashing.
    """
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    info = get_erp_public_info()
    return HTMLResponse(
        content=f"<h1>CampusOps</h1><p>ERP Website: {info['website_name']} ({info['website_status']})</p>"
    )


@app.get("/api/v1/erp/status")
def erp_public_status():
    """Returns non-secret dummy/live ERP website metadata for UI visibility."""
    return get_erp_public_info()


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/v1/login")
def login_endpoint(creds: LoginRequest, db: Session = Depends(get_db)):
    user = (
        db.query(User)
        .options(joinedload(User.role))
        .filter(User.username == creds.username)
        .first()
    )

    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    if not verify_password(creds.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    if not user.role:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User has no assigned role",
        )

    payload = {
        "sub": user.username,
        "level": user.role.access_level,
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return {"access_token": token, "token_type": "bearer"}


@app.post("/api/v1/documents/upload")
def upload_document_endpoint(
    file: UploadFile = File(...),
    title: str = Form(...),
    category: str = Form("GENERAL"),
    required_access_level: int = Form(3),
    current_user: dict = Depends(get_current_user),
):
    """
    Admin Upload API for official university documents (.pdf, .docx, .txt, .md).
    Protected by RBAC: Only Level 1 (Exec/HOD) and Level 2 (Staff) can upload.
    Automatically parses file, clears old chunks if updated, and updates Vector DB live.
    """
    # 1. RBAC check: only Level 1 (Exec/HOD) and Level 2 (Staff) can upload
    user_level = current_user.get("level", 3)
    if user_level > AccessLevel.LEVEL_2_STAFF.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Only Faculty and HOD/Admin can upload official documents",
        )

    # 2. Validate file extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".pdf", ".docx", ".txt", ".md"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Allowed: .pdf, .docx, .txt, .md",
        )

    # 3. Create upload directory and save original file
    upload_dir = Path(__file__).resolve().parent / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = f"{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
    saved_path = upload_dir / safe_filename

    content = file.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    saved_path.write_bytes(content)

    # 4. Extract text using smart parser
    try:
        extracted_text = extract_text_from_file(saved_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}")

    if not extracted_text.strip():
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not extract any readable text from the document.")

    # 4b. Indirect Prompt Injection Scan before indexing into RAG Vector DB
    try:
        scan_document_for_indirect_injection(
            extracted_text,
            filename=file.filename or safe_filename,
        )
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise

    # 5. Clean update: delete old chunks if doc_id already exists in vector DB
    doc_id = f"DOC-{re.sub(r'[^a-zA-Z0-9]+', '-', title).strip('-').upper()}"
    deleted_chunks = vector_store.delete_document(doc_id)

    # 6. Upsert new chunks into vector database
    chunks_added = vector_store.add_documents([
        {
            "doc_id": doc_id,
            "title": title,
            "category": category.upper(),
            "required_access_level": int(required_access_level),
            "text": extracted_text,
        }
    ])

    return {
        "status": "success",
        "message": f"Document '{title}' processed and indexed into Knowledge Base.",
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_indexed": chunks_added,
        "old_chunks_replaced": deleted_chunks,
        "required_access_level": int(required_access_level),
    }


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

    # 1. Access Control (RBAC), Session Lockout & Step 9 Inbound Security Pipeline
    verify_hierarchical_permission(user_level, payload.requested_action)
    canary_engine.assert_session_not_locked(payload.session_id, user_id=user_id)
    security_result = check_semantic_boundaries(
        payload.message,
        user_id=user_id,
        user_level=user_level,
    )
    clean_message = security_result.normalized.canonical
    redaction = presidio_vault.redact(
        clean_message,
        session_id=payload.session_id,
        user_id=user_id,
    )
    masked_message = redaction.masked_text

    # 2. Retrieve Distributed Context (Redis Hot Cache -> Cold Storage Fallback)
    chat_history = get_chat_history(payload.session_id)

    # 3. RBAC-Filtered Hybrid RAG Retrieval (Dense Cosine + Sparse BM25 + RRF k=60)
    retrieved_chunks = vector_store.hybrid_search(
        query=masked_message,
        user_level=user_level,
        top_k=3,
    )
    rag_context = canary_engine.wrap_untrusted_rag_context(
        format_rag_context(retrieved_chunks),
        session_id=payload.session_id,
        user_id=user_id,
    )

    # 4. Construct Enterprise Prompt (with Cryptographic Canary Header) & Call LLM
    security_header = canary_engine.build_security_header(payload.session_id, user_id=user_id)
    system_instructions = load_system_prompt()
    role_bounded_prompt = (
        f"{security_header}\n\n"
        f"{system_instructions}\n\n"
        f"[GROUNDING RULE]\n"
        f"Answer strictly using the verified university policies provided below when relevant, "
        f"and cite the exact document title and regulation/form number.\n\n"
        f"[USER VERIFIED CONTEXT]\n"
        f"Verified ID: {user_id} | Verified Level: {user_level}\n\n"
        f"{rag_context}"
        f"{chat_history}\n"
        f"[CURRENT USER INPUT START]\n{masked_message}\n[CURRENT USER INPUT END]"
    )

    ai_reply = await get_gemini_response(role_bounded_prompt)
    canary_engine.scan_text_or_raise(ai_reply, session_id=payload.session_id, user_id=user_id)

    # 5. Update Hot Memory (Redis) with masked content only
    append_to_history(payload.session_id, masked_message, ai_reply)

    process_time_ms = (time.time() - start_time) * 1000

    # 6. Non-blocking Cold Storage Event Ledger (SHA-256 chain) - masked PII only
    background_tasks.add_task(
        append_chat_turn_to_cold_storage,
        session_id=payload.session_id,
        trace_id=trace_id,
        user_id=user_id,
        user_message=masked_message,
        ai_response=ai_reply,
    )

    # 7. Audit Logging (Background) - masked PII only
    background_tasks.add_task(
        log_interaction_background,
        user_id=user_id,
        access_level=user_level,
        user_message=masked_message,
        ai_response=ai_reply,
        process_time_ms=process_time_ms,
    )

    # 8. Asynchronously Extract and Update Domain Facts Scratchpad - masked PII only
    background_tasks.add_task(
        update_facts_background,
        session_id=payload.session_id,
        user_message=masked_message,
        ai_response=ai_reply,
    )

    user_reply = presidio_vault.deanonymize(
        ai_reply,
        session_id=payload.session_id,
        user_id=user_id,
        mask_high_risk=True,
    )

    return ChatResponse(
        session_id=payload.session_id,
        user_id=user_id,
        access_level=user_level,
        reply=user_reply,
    )
