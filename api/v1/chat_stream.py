import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    from dependencies.auth import get_current_user
    from models.identity import ChatRequest
    from services.rbac import verify_hierarchical_permission
    from services.guardrails import check_semantic_boundaries
    from services.memory import get_chat_history, append_to_history
    from services.llm import get_gemini_response
    from services.rag.vector_store import vector_store, format_rag_context
    from services.events.event_store import append_chat_turn_to_cold_storage
    from services.audit import log_interaction_background
except ImportError:
    from campusops.dependencies.auth import get_current_user
    from campusops.models.identity import ChatRequest
    from campusops.services.rbac import verify_hierarchical_permission
    from campusops.services.guardrails import check_semantic_boundaries
    from campusops.services.memory import get_chat_history, append_to_history
    from campusops.services.llm import get_gemini_response
    from campusops.services.rag.vector_store import vector_store, format_rag_context
    from campusops.services.events.event_store import append_chat_turn_to_cold_storage
    from campusops.services.audit import log_interaction_background

import sys
from pathlib import Path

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
except ImportError:
    from campusops.mcp_servers.student_erp.server import (
        get_fee_status,
        get_my_attendance,
        get_my_grades,
    )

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


async def _maybe_run_erp_tool(message: str, student_id: str) -> Optional[dict[str, Any]]:
    """Routes personal ERP intents directly to the FastMCP tool functions."""
    lowered = message.lower()
    if any(k in lowered for k in ("my attendance", "attendance percentage", "classes missed")):
        return {"tool": "get_my_attendance", "result": await get_my_attendance(student_id=student_id)}
    if any(k in lowered for k in ("my grades", "my cgpa", "my sgpa", "my result", "backlogs")):
        return {"tool": "get_my_grades", "result": await get_my_grades(student_id=student_id)}
    if any(k in lowered for k in ("my fee", "fee status", "pending dues", "challan")):
        return {"tool": "get_fee_status", "result": await get_fee_status(student_id=student_id)}
    return None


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

    # Deterministic pre-stream gates (raise standard HTTP 403/400 before opening SSE stream)
    verify_hierarchical_permission(user_level, payload.requested_action)
    check_semantic_boundaries(payload.message)

    async def event_generator() -> AsyncGenerator[str, None]:
        citations_count = 0
        token_index = 0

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
            query=payload.message,
            user_level=user_level,
            top_k=3,
        )
        rag_context = format_rag_context(retrieved_chunks)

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
        erp_result = await _maybe_run_erp_tool(payload.message, student_id=user_id)
        if erp_result is not None:
            yield format_sse(
                "status",
                StatusEventPayload(
                    step="tool_execution",
                    message=f"Querying Student ERP via MCP tool '{erp_result['tool']}'...",
                ),
            )
            erp_tool_block = (
                f"\n[VERIFIED ERP TOOL OUTPUT: {erp_result['tool']}]\n"
                f"{json.dumps(erp_result['result'], indent=2)}\n"
            )

        # 4. Optional HITL Approval Interrupt Event
        hitl = _detect_hitl_action(payload.message)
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

        prompt = (
            "[GROUNDING RULE]\n"
            "Answer strictly using the verified university policies and ERP tool output below. "
            "Cite exact document titles and never fabricate student records.\n\n"
            f"[USER VERIFIED CONTEXT]\nVerified ID: {user_id} | Verified Level: {user_level}\n\n"
            f"{rag_context}"
            f"{erp_tool_block}"
            f"{chat_history}\n"
            f"[CURRENT USER INPUT START]\n{payload.message}\n[CURRENT USER INPUT END]"
        )

        ai_reply = await get_gemini_response(prompt)

        async for chunk_text in _stream_text_chunks(ai_reply):
            if await request.is_disconnected():
                return
            yield format_sse(
                "token",
                TokenEventPayload(text=chunk_text, index=token_index),
            )
            token_index += 1

        # 6. Persistence (Hot Memory + Background Cold Ledger & Audit)
        append_to_history(payload.session_id, payload.message, ai_reply)
        process_time_ms = round((time.time() - start_time) * 1000, 2)

        background_tasks.add_task(
            append_chat_turn_to_cold_storage,
            session_id=payload.session_id,
            trace_id=trace_id,
            user_id=user_id,
            user_message=payload.message,
            ai_response=ai_reply,
        )
        background_tasks.add_task(
            log_interaction_background,
            user_id=user_id,
            access_level=user_level,
            user_message=payload.message,
            ai_response=ai_reply,
            process_time_ms=process_time_ms,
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
