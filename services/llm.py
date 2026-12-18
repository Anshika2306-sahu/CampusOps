"""
Gemini LLM Gateway protected by the Semantic AI Circuit Breaker (Step 10 - Problem 4).

Fallback hierarchy:
- Primary: `GEMINI_PRIMARY_MODEL` (default: `gemini-3.5-flash-lite`)
- Level 1 Fallback: `GEMINI_FALLBACK_MODEL` (default: `gemini-2.5-flash`, same API key)
- Level 2 Safe Degraded Mode: zero-LLM grounded snippet extracted from verified
  RAG / ERP context inside the prompt so CampusOps never hangs or crashes.
"""

from __future__ import annotations

import os
import re
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai

if __package__ and __package__.startswith("campusops."):
    from campusops.services.resilience.circuit_breaker import (
        CircuitExecutionResult,
        SemanticCircuitBreaker,
        llm_circuit_breaker,
    )
else:
    try:
        from services.resilience.circuit_breaker import (
            CircuitExecutionResult,
            SemanticCircuitBreaker,
            llm_circuit_breaker,
        )
    except ImportError:
        from campusops.services.resilience.circuit_breaker import (
            CircuitExecutionResult,
            SemanticCircuitBreaker,
            llm_circuit_breaker,
        )

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY is missing in environment variables!")

client = genai.Client(api_key=api_key) if api_key else None

PRIMARY_MODEL = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

_RAG_SNIPPET_RE = re.compile(r"\[Document\s*\d+.*?\]\s*(.+?)(?=\n\[|$)", re.DOTALL | re.IGNORECASE)


def _build_safe_degraded_reply(prompt: str, reason: str) -> str:
    """
    Level 2 fallback when Gemini is unavailable or the circuit breaker is OPEN.
    Surfaces any verified RAG/ERP context present in the prompt without calling an LLM.
    """
    header = (
        "[CampusOps Safe Mode] The primary AI model is temporarily unavailable; "
        "returning verified offline guidance."
    )
    snippets = [m.strip() for m in _RAG_SNIPPET_RE.findall(prompt or "") if m.strip()]
    if snippets:
        preview = "\n\n".join(snippets[:2])[:700]
        return f"{header}\n\nRelevant verified university policy context:\n{preview}"
    return f"{header}\nReason: {reason}"


async def _call_gemini_model(
    model_name: str,
    prompt: str,
    *,
    genai_client: Optional[Any] = None,
) -> str:
    active_client = genai_client if genai_client is not None else client
    if active_client is None:
        raise RuntimeError("GEMINI_API_KEY is missing in environment variables.")
    response = await active_client.aio.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    text = getattr(response, "text", None)
    if not text or not str(text).strip():
        raise ValueError(f"Empty response returned by Gemini model '{model_name}'.")
    return str(text)


async def generate_with_resilience(
    prompt: str,
    *,
    breaker: Optional[SemanticCircuitBreaker] = None,
    genai_client: Optional[Any] = None,
    primary_model: Optional[str] = None,
    fallback_model: Optional[str] = None,
) -> CircuitExecutionResult:
    """
    Executes Gemini generation behind `SemanticCircuitBreaker` with:
    - Level 1: secondary Gemini model switch
    - Level 2: zero-LLM Safe Degraded Mode
    """
    active_breaker = breaker or llm_circuit_breaker
    p_model = primary_model or PRIMARY_MODEL
    f_model = fallback_model or FALLBACK_MODEL

    level1_fn = (
        (lambda: _call_gemini_model(f_model, prompt, genai_client=genai_client))
        if f_model and f_model != p_model
        else None
    )

    return await active_breaker.execute(
        primary_fn=lambda: _call_gemini_model(p_model, prompt, genai_client=genai_client),
        level1_fallback_fn=level1_fn,
        level2_degraded_fn=lambda reason: _build_safe_degraded_reply(prompt, reason),
    )


async def get_gemini_response(prompt: str) -> str:
    """
    Backwards-compatible async entry point used by FastAPI chat, SSE stream, and memory.
    Protected by `llm_circuit_breaker` with Level 1 model switch + Level 2 safe mode.
    """
    result = await generate_with_resilience(prompt)
    return str(result.value)
