"""
Step 8: Typed Server-Sent Events (SSE) Chat Streaming Endpoint.

NOTE: DUMMY ERP WEBSITE & TOKEN SETUP
The external university ERP website (`ERP_WEBSITE_NAME=acad.in`) and
`ERP_API_TOKEN` are currently DUMMY placeholders (not functioning yet).
ERP calls run safely via `MockERPService` / `SafeFallbackERPService` and
any unexpected stream error emits a structured SSE `error` event so the app
never crashes.
"""

import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Literal, Optional

import jwt
from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

try:
    from dependencies.auth import ALGORITHM, SECRET_KEY, get_current_user
    from models.identity import ChatRequest
    from services.rbac import verify_hierarchical_permission
    from services.guardrails import run_inbound_security_pipeline
    from services.security import CanaryBreachError, canary_engine, presidio_vault
    from services.memory import (
        get_chat_history,
        append_to_history,
        update_facts_background,
    )
    from services.llm import get_gemini_response
    from services.rag.vector_store import vector_store, format_rag_context
    from services.events.event_store import append_chat_turn_to_cold_storage
    from services.audit import log_interaction_background
except ImportError:
    from campusops.dependencies.auth import ALGORITHM, SECRET_KEY, get_current_user
    from campusops.models.identity import ChatRequest
    from campusops.services.rbac import verify_hierarchical_permission
    from campusops.services.guardrails import run_inbound_security_pipeline
    from campusops.services.security import CanaryBreachError, canary_engine, presidio_vault
    from campusops.services.memory import (
        get_chat_history,
        append_to_history,
        update_facts_background,
    )
    from campusops.services.llm import get_gemini_response
    from campusops.services.rag.vector_store import vector_store, format_rag_context
    from campusops.services.events.event_store import append_chat_turn_to_cold_storage
    from campusops.services.audit import log_interaction_background

# Add project root to sys.path so mcp_servers can be found even when running inside campusops/
_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

try:
    from mcp_servers.student_erp.server import (
        get_fee_status,
        get_my_attendance,
        get_my_grades,
    )
    from mcp_servers.student_erp.service import get_erp_public_info
except ImportError:
    from campusops.mcp_servers.student_erp.server import (
        get_fee_status,
        get_my_attendance,
        get_my_grades,
    )
    from campusops.mcp_servers.student_erp.service import get_erp_public_info

router = APIRouter(prefix="/api/v1/chat", tags=["Chat Streaming"])


# ---------------------------------------------------------------------------
# Typed SSE Payload Contracts
# ---------------------------------------------------------------------------

class StatusEventPayload(BaseModel):
    step: Literal["auth", "retrieval", "tool_execution", "generation", "persistence"]
    message: str


class CitationEventPayload(BaseModel):
    doc_id: str
    title: str
    chunk_id: str
    category: str
    score: float


class TokenEventPayload(BaseModel):
    text: str
    index: int


class ApprovalRequiredPayload(BaseModel):
    approval_id: str
    action: str
    approver_role: str
    summary: str
    expires_in_seconds: int = 3600


class DoneEventPayload(BaseModel):
    trace_id: str
    session_id: str
    latency_ms: float
    citations_count: int
    approx_output_tokens: int


class ErrorEventPayload(BaseModel):
    error_code: str
    message: str
    erp_website: str


def _load_system_prompt() -> str:
    candidates = [
        Path("txt/system_prompt.txt"),
        Path(__file__).resolve().parent.parent.parent / "txt" / "system_prompt.txt",
    ]
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8")
    return "You are CampusOps, the official Enterprise AI Agent for the university."


def format_sse(event: str, payload: BaseModel | dict[str, Any]) -> str:
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# Lightweight Tool & HITL Router Helpers
# ---------------------------------------------------------------------------

HITL_TRIGGER_KEYWORDS = (
    "revaluation",
    "condonation",
    "night outpass",
    "room transfer",
    "fee waiver",
)


def _detect_hitl_action(message: str) -> Optional[tuple[str, str]]:
    lowered = message.lower()
    if "revaluation" in lowered:
        return ("apply_grade_revaluation", "EXAM_CELL")
    if "condonation" in lowered and ("apply" in lowered or "submit" in lowered):
        return ("submit_medical_condonation", "HOD")
    if "night outpass" in lowered and ("apply" in lowered or "request" in lowered):
        return ("apply_night_outpass", "HOSTEL_WARDEN")
    if "room transfer" in lowered:
        return ("request_hostel_room_transfer", "HOSTEL_WARDEN")
    if "fee waiver" in lowered and ("apply" in lowered or "request" in lowered):
        return ("apply_mcm_fee_waiver", "FINANCE")
    return None


def _issue_scoped_erp_token(user_id: str, user_level: int, scope: str) -> str:
    """Issues a short-lived downscoped JWT for FastMCP ERP tool verification."""
    now = int(time.time())
    return jwt.encode(
        {
            "sub": user_id.strip().upper(),
            "level": user_level,
            "scope": scope,
            "iat": now,
            "exp": now + 120,
        },
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


async def _maybe_run_erp_tool(
    message: str,
    student_id: str,
    user_level: int = 3,
) -> Optional[dict[str, Any]]:
    """Routes personal ERP intents directly to the FastMCP tool functions with a scoped token."""
    lowered = message.lower()
    if any(k in lowered for k in ("my attendance", "my attendence", "check attendance", "attendance percentage", "classes missed")):
        scoped_token = _issue_scoped_erp_token(student_id, user_level, "attendance:read:self")
        return {
            "tool": "get_my_attendance",
            "result": await get_my_attendance(student_id=student_id, scoped_token=scoped_token),
        }
    if any(k in lowered for k in ("my grades", "my cgpa", "my sgpa", "my result", "backlogs")):
        scoped_token = _issue_scoped_erp_token(student_id, user_level, "grades:read:self")
        return {
            "tool": "get_my_grades",
            "result": await get_my_grades(student_id=student_id, scoped_token=scoped_token),
        }
    if any(k in lowered for k in ("my fee", "fee status", "pending dues", "challan")):
        scoped_token = _issue_scoped_erp_token(student_id, user_level, "fees:read:self")
        return {
            "tool": "get_fee_status",
            "result": await get_fee_status(student_id=student_id, scoped_token=scoped_token),
        }
    return None


def _build_offline_fallback_reply(
    erp_result: Optional[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
    erp_info: dict[str, Any],
) -> str:
    """Grounded fallback text when the remote LLM is unreachable/offline."""
    parts = [
        f"[CampusOps Safe Mode | ERP Website: {erp_info['website_name']} ({erp_info['website_status']})]"
    ]
    if erp_result is not None:
        res = erp_result.get("result", {})
        if res.get("ok"):
            parts.append(
                f"MCP tool '{erp_result['tool']}' data: {json.dumps(res.get('data', {}), ensure_ascii=False)}"
            )
        else:
            parts.append(f"MCP tool notice: {res.get('message', 'ERP unavailable')}")
    if retrieved_chunks:
        titles = ", ".join(c["title"] for c in retrieved_chunks)
        parts.append(f"Relevant policy documents found: {titles}.")
    return "\n".join(parts)


async def _stream_text_chunks(text: str, words_per_chunk: int = 4) -> AsyncGenerator[str, None]:
    words = text.split(" ")
    for i in range(0, len(words), words_per_chunk):
        chunk = " ".join(words[i : i + words_per_chunk])
        if i + words_per_chunk < len(words):
            chunk += " "
        yield chunk
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------
# SSE Endpoint: POST /api/v1/chat/stream
# ---------------------------------------------------------------------------

@router.get("/erp-status")
def erp_status_endpoint() -> dict[str, Any]:
    """Exposes dummy/live ERP website metadata safely for UI screen visibility."""
    return get_erp_public_info()


@router.post("/stream")
async def chat_stream_endpoint(
    request: Request,
    payload: ChatRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user),
) -> StreamingResponse:
    start_time = time.time()
    trace_id = uuid.uuid4().hex
    user_id = current_user["user_id"]
    user_level = current_user["level"]
    erp_info = get_erp_public_info()

    # Deterministic pre-stream gates (raise standard HTTP 403/400/423/429 before opening SSE stream)
    verify_hierarchical_permission(user_level, payload.requested_action)
    canary_engine.assert_session_not_locked(payload.session_id, user_id=user_id)
    security_result = run_inbound_security_pipeline(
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

    async def event_generator() -> AsyncGenerator[str, None]:
        citations_count = 0
        token_index = 0

        try:
            # 0. Status: Auth & RBAC verified
            yield format_sse(
                "status",
                StatusEventPayload(
                    step="auth",
                    message=f"Verified identity '{user_id}' (Level {user_level}).",
                ),
            )

            # 1. Status: Retrieval
            yield format_sse(
                "status",
                StatusEventPayload(
                    step="retrieval",
                    message="Searching university knowledge base and conversation memory...",
                ),
            )

            chat_history = get_chat_history(payload.session_id)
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

            # 2. Citations
            for chunk in retrieved_chunks:
                citations_count += 1
                yield format_sse(
                    "citation",
                    CitationEventPayload(
                        doc_id=chunk["doc_id"],
                        title=chunk["title"],
                        chunk_id=chunk["chunk_id"],
                        category=chunk["category"],
                        score=chunk["rrf_score"],
                    ),
                )

            # 3. Optional FastMCP ERP Tool Call
            erp_tool_block = ""
            canary_engine.scan_tool_args_or_raise(
                {"message": masked_message, "student_id": user_id},
                session_id=payload.session_id,
                user_id=user_id,
            )
            erp_result = await _maybe_run_erp_tool(
                masked_message,
                student_id=user_id,
                user_level=user_level,
            )
            if erp_result is not None:
                yield format_sse(
                    "status",
                    StatusEventPayload(
                        step="tool_execution",
                        message=(
                            f"Querying {erp_info['website_name']} via MCP tool "
                            f"'{erp_result['tool']}' ({erp_info['website_status']})..."
                        ),
                    ),
                )
                erp_tool_block = (
                    f"\n[VERIFIED ERP TOOL OUTPUT: {erp_result['tool']} | "
                    f"website={erp_info['website_name']} ({erp_info['website_status']})]\n"
                    f"{json.dumps(erp_result['result'], indent=2)}\n"
                )

            # 4. Optional HITL Approval Interrupt Event
            hitl = _detect_hitl_action(masked_message)
            if hitl is not None:
                action_name, approver_role = hitl
                yield format_sse(
                    "approval_required",
                    ApprovalRequiredPayload(
                        approval_id=f"apr_{uuid.uuid4().hex[:12]}",
                        action=action_name,
                        approver_role=approver_role,
                        summary=f"Action '{action_name}' requires {approver_role} authorization before execution.",
                    ),
                )

            # 5. Generation & Incremental Token Streaming
            yield format_sse(
                "status",
                StatusEventPayload(
                    step="generation",
                    message="Synthesizing grounded response...",
                ),
            )

            security_header = canary_engine.build_security_header(
                payload.session_id,
                user_id=user_id,
            )
            system_instructions = _load_system_prompt()
            prompt = (
                f"{security_header}\n\n"
                f"{system_instructions}\n\n"
                "[GROUNDING RULE]\n"
                "Answer strictly using the verified university policies and ERP tool output below. "
                "Cite exact document titles and never fabricate student records.\n\n"
                f"[USER VERIFIED CONTEXT]\nVerified ID: {user_id} | Verified Level: {user_level}\n\n"
                f"{rag_context}"
                f"{erp_tool_block}"
                f"{chat_history}\n"
                f"[CURRENT USER INPUT START]\n{masked_message}\n[CURRENT USER INPUT END]"
            )

            ai_reply = await get_gemini_response(prompt)
            if ai_reply.startswith("AI Generation Error:") or ai_reply.startswith("[CampusOps Safe Mode]"):
                ai_reply = _build_offline_fallback_reply(erp_result, retrieved_chunks, erp_info)

            stream_reply = presidio_vault.deanonymize(
                ai_reply,
                session_id=payload.session_id,
                user_id=user_id,
                mask_high_risk=True,
            )

            async for chunk_text in canary_engine.scan_stream(
                _stream_text_chunks(stream_reply),
                session_id=payload.session_id,
                user_id=user_id,
            ):
                if await request.is_disconnected():
                    return
                yield format_sse(
                    "token",
                    TokenEventPayload(text=chunk_text, index=token_index),
                )
                token_index += 1

            # 6. Persistence (Hot Memory + Background Cold Ledger, Audit & Facts)
            yield format_sse(
                "status",
                StatusEventPayload(
                    step="persistence",
                    message="Saving conversation trace and audit ledger...",
                ),
            )
            append_to_history(payload.session_id, masked_message, ai_reply)
            process_time_ms = round((time.time() - start_time) * 1000, 2)

            background_tasks.add_task(
                append_chat_turn_to_cold_storage,
                session_id=payload.session_id,
                trace_id=trace_id,
                user_id=user_id,
                user_message=masked_message,
                ai_response=ai_reply,
            )
            background_tasks.add_task(
                log_interaction_background,
                user_id=user_id,
                access_level=user_level,
                user_message=masked_message,
                ai_response=ai_reply,
                process_time_ms=process_time_ms,
            )
            background_tasks.add_task(
                update_facts_background,
                session_id=payload.session_id,
                user_message=masked_message,
                ai_response=ai_reply,
            )

            # 7. Final Done Event
            yield format_sse(
                "done",
                DoneEventPayload(
                    trace_id=trace_id,
                    session_id=payload.session_id,
                    latency_ms=process_time_ms,
                    citations_count=citations_count,
                    approx_output_tokens=len(ai_reply.split()),
                ),
            )
        except CanaryBreachError as exc:
            process_time_ms = round((time.time() - start_time) * 1000, 2)
            yield format_sse(
                "error",
                ErrorEventPayload(
                    error_code="CANARY_BREACH_DETECTED",
                    message=(
                        "Security Block: Instruction boundary breach detected "
                        f"({exc.reason}). Stream severed and session locked."
                    ),
                    erp_website=str(erp_info["website_name"]),
                ),
            )
            yield format_sse(
                "done",
                DoneEventPayload(
                    trace_id=trace_id,
                    session_id=payload.session_id,
                    latency_ms=process_time_ms,
                    citations_count=citations_count,
                    approx_output_tokens=token_index,
                ),
            )
        except Exception as exc:
            process_time_ms = round((time.time() - start_time) * 1000, 2)
            yield format_sse(
                "error",
                ErrorEventPayload(
                    error_code="STREAM_RECOVERY_ERROR",
                    message=f"Non-fatal stream error handled safely: {exc}",
                    erp_website=str(erp_info["website_name"]),
                ),
            )
            yield format_sse(
                "done",
                DoneEventPayload(
                    trace_id=trace_id,
                    session_id=payload.session_id,
                    latency_ms=process_time_ms,
                    citations_count=citations_count,
                    approx_output_tokens=token_index,
                ),
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Trace-Id": trace_id,
        },
    )
