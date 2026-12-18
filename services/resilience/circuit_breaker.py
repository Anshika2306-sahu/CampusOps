"""
Step 10 — Problem 4: Semantic AI Circuit Breaker.

3-state Finite State Machine (`CLOSED` -> `OPEN` -> `HALF_OPEN`) backed by Redis
with a thread-safe in-memory fallback:

- Trips on **Infra failures**: 3 consecutive HTTP 429/5xx, timeouts, or SDK errors.
- Trips on **Semantic AI degradation**:
    * 3 consecutive Self-RAG faithfulness scores < 0.50, OR
    * 3 consecutive invalid JSON schema tool outputs.
- While `OPEN`: bypasses the failing primary model immediately (fail-fast) and
  routes callers to Level 1 (backup Gemini model) or Level 2 (Safe Degraded Mode).
- After `recovery_timeout_seconds`: transitions to `HALF_OPEN` and allows a
  single probe request to either restore `CLOSED` or trip back to `OPEN`.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Iterable, Optional, TypeVar

import redis
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

T = TypeVar("T")
_REDIS_RETRY_COOLDOWN_SEC = 30.0


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitOpenError(RuntimeError):
    """Raised when a caller requests strict execution while the circuit is OPEN."""

    def __init__(self, name: str, reason: str, retry_after_seconds: float) -> None:
        super().__init__(
            f"Circuit '{name}' is OPEN ({reason}). Retry after {retry_after_seconds:.1f}s."
        )
        self.name = name
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds


class SemanticValidationError(ValueError):
    """Raised when AI output fails JSON schema or faithfulness checks."""


@dataclass(frozen=True)
class CircuitSnapshot:
    name: str
    state: CircuitState
    infra_failures: int
    semantic_failures: int
    last_failure_reason: Optional[str]
    opened_until: float
    backend: str


@dataclass(frozen=True)
class CircuitExecutionResult:
    value: Any
    source: str  # "primary" | "level1_fallback" | "level2_degraded"
    circuit_state: CircuitState


class SemanticCircuitBreaker:
    """
    Redis-backed (with in-memory fallback) 3-state Semantic AI Circuit Breaker.
    """

    def __init__(
        self,
        name: str = "gemini_primary",
        *,
        infra_failure_threshold: int = 3,
        semantic_failure_threshold: int = 3,
        faithfulness_threshold: float = 0.50,
        recovery_timeout_seconds: float = 30.0,
        redis_url: Optional[str] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.name = name
        self.infra_failure_threshold = max(1, int(infra_failure_threshold))
        self.semantic_failure_threshold = max(1, int(semantic_failure_threshold))
        self.faithfulness_threshold = float(faithfulness_threshold)
        self.recovery_timeout_seconds = max(0.1, float(recovery_timeout_seconds))
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._redis_retry_after = 0.0

        # In-memory fallback state
        self._mem_state: dict[str, Any] = self._default_state_dict()

        if redis_url is None:
            redis_url = os.getenv("REDIS_URL") or os.getenv("UPSTASH_REDIS_URL") or ""
        self._redis_url = redis_url.strip()
        self._redis_client: Optional[redis.Redis] = None
        if self._redis_url:
            try:
                self._redis_client = redis.Redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.5,
                    socket_timeout=1.5,
                )
            except Exception as exc:
                logger.warning("CircuitBreaker Redis init failed, using memory: %s", exc)
                self._redis_client = None

    def _default_state_dict(self) -> dict[str, Any]:
        return {
            "state": CircuitState.CLOSED.value,
            "infra_failures": 0,
            "semantic_failures": 0,
            "opened_until": 0.0,
            "half_open_probe_in_flight": False,
            "last_failure_reason": None,
        }

    def _redis_key(self) -> str:
        return f"cb:{self.name}:state"

    def _active_redis(self) -> Optional[redis.Redis]:
        if not self._redis_client:
            return None
        if self._clock() < self._redis_retry_after:
            return None
        return self._redis_client

    def _mark_redis_down(self, exc: Exception) -> None:
        logger.warning("CircuitBreaker Redis error (%s); using in-memory state.", exc)
        self._redis_retry_after = self._clock() + _REDIS_RETRY_COOLDOWN_SEC

    def _load_state(self) -> tuple[dict[str, Any], str]:
        client = self._active_redis()
        if client is not None:
            try:
                raw = client.get(self._redis_key())
                if raw:
                    data = json.loads(raw)
                else:
                    data = self._default_state_dict()
                return data, "redis"
            except Exception as exc:
                self._mark_redis_down(exc)

        return dict(self._mem_state), "memory"

    def _save_state(self, data: dict[str, Any], backend: str) -> None:
        self._mem_state = dict(data)
        if backend == "redis":
            client = self._active_redis()
            if client is not None:
                try:
                    ttl = int(max(60, self.recovery_timeout_seconds * 4))
                    client.set(self._redis_key(), json.dumps(data), ex=ttl)
                except Exception as exc:
                    self._mark_redis_down(exc)

    def _refresh_open_to_half_open(self, data: dict[str, Any]) -> bool:
        """Transitions OPEN -> HALF_OPEN once cooldown elapses. Returns True if changed."""
        if (
            data.get("state") == CircuitState.OPEN.value
            and self._clock() >= float(data.get("opened_until", 0.0))
        ):
            data["state"] = CircuitState.HALF_OPEN.value
            data["half_open_probe_in_flight"] = False
            return True
        return False

    def snapshot(self) -> CircuitSnapshot:
        with self._lock:
            data, backend = self._load_state()
            if self._refresh_open_to_half_open(data):
                self._save_state(data, backend)
            return CircuitSnapshot(
                name=self.name,
                state=CircuitState(data["state"]),
                infra_failures=int(data["infra_failures"]),
                semantic_failures=int(data["semantic_failures"]),
                last_failure_reason=data.get("last_failure_reason"),
                opened_until=float(data.get("opened_until", 0.0)),
                backend=backend,
            )

    def get_state(self) -> CircuitState:
        return self.snapshot().state

    def allow_request(self) -> bool:
        """
        Determines whether a call to the primary model should proceed.
        In HALF_OPEN, allows a single probe request at a time.
        """
        with self._lock:
            data, backend = self._load_state()
            changed = self._refresh_open_to_half_open(data)
            state = CircuitState(data["state"])

            if state == CircuitState.CLOSED:
                if changed:
                    self._save_state(data, backend)
                return True

            if state == CircuitState.OPEN:
                if changed:
                    self._save_state(data, backend)
                return False

            # HALF_OPEN: permit only 1 probe call until it resolves
            if not data.get("half_open_probe_in_flight", False):
                data["half_open_probe_in_flight"] = True
                self._save_state(data, backend)
                return True
            return False

    def record_success(self) -> CircuitState:
        with self._lock:
            data, backend = self._load_state()
            data["state"] = CircuitState.CLOSED.value
            data["infra_failures"] = 0
            data["semantic_failures"] = 0
            data["opened_until"] = 0.0
            data["half_open_probe_in_flight"] = False
            data["last_failure_reason"] = None
            self._save_state(data, backend)
            return CircuitState.CLOSED

    def _trip_open(self, data: dict[str, Any], reason: str) -> None:
        data["state"] = CircuitState.OPEN.value
        data["opened_until"] = self._clock() + self.recovery_timeout_seconds
        data["half_open_probe_in_flight"] = False
        data["last_failure_reason"] = reason[:500]
        logger.warning(
            "SemanticCircuitBreaker '%s' TRIPPED OPEN for %.1fs: %s",
            self.name,
            self.recovery_timeout_seconds,
            reason,
        )

    def record_infra_failure(self, reason: str) -> CircuitState:
        with self._lock:
            data, backend = self._load_state()
            self._refresh_open_to_half_open(data)
            state = CircuitState(data["state"])

            data["infra_failures"] = int(data.get("infra_failures", 0)) + 1
            data["last_failure_reason"] = reason[:500]

            if state == CircuitState.HALF_OPEN or (
                data["infra_failures"] >= self.infra_failure_threshold
            ):
                self._trip_open(data, f"Infra failure: {reason}")
            self._save_state(data, backend)
            return CircuitState(data["state"])

    def record_semantic_failure(
        self,
        reason: str,
        *,
        faithfulness_score: Optional[float] = None,
        invalid_json: bool = False,
    ) -> CircuitState:
        with self._lock:
            data, backend = self._load_state()
            self._refresh_open_to_half_open(data)
            state = CircuitState(data["state"])

            data["semantic_failures"] = int(data.get("semantic_failures", 0)) + 1
            detail = reason
            if faithfulness_score is not None:
                detail = f"Faithfulness {faithfulness_score:.2f} < {self.faithfulness_threshold:.2f}: {reason}"
            elif invalid_json:
                detail = f"Invalid JSON schema: {reason}"
            data["last_failure_reason"] = detail[:500]

            if state == CircuitState.HALF_OPEN or (
                data["semantic_failures"] >= self.semantic_failure_threshold
            ):
                self._trip_open(data, f"Semantic degradation: {detail}")
            self._save_state(data, backend)
            return CircuitState(data["state"])

    def evaluate_faithfulness(self, score: float, reason: str = "Low Self-RAG grounding") -> bool:
        """
        Records a semantic failure if `score < faithfulness_threshold`.
        Returns True if score passed, False if degraded.
        """
        if float(score) < self.faithfulness_threshold:
            self.record_semantic_failure(reason, faithfulness_score=float(score))
            return False
        self.record_success()
        return True

    def validate_json_output(
        self,
        raw_text: str,
        *,
        required_keys: Optional[Iterable[str]] = None,
    ) -> dict[str, Any]:
        """
        Parses JSON tool output from an LLM/SLM and records a semantic failure
        if the output is invalid JSON or missing required schema keys.
        """
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            parsed = json.loads(cleaned)
        except Exception as exc:
            self.record_semantic_failure(str(exc), invalid_json=True)
            raise SemanticValidationError(f"Malformed JSON output: {exc}") from exc

        if not isinstance(parsed, dict):
            msg = f"Expected JSON object, got {type(parsed).__name__}"
            self.record_semantic_failure(msg, invalid_json=True)
            raise SemanticValidationError(msg)

        if required_keys:
            missing = [k for k in required_keys if k not in parsed]
            if missing:
                msg = f"Missing required keys: {missing}"
                self.record_semantic_failure(msg, invalid_json=True)
                raise SemanticValidationError(msg)

        return parsed

    def reset(self) -> None:
        with self._lock:
            _, backend = self._load_state()
            self._save_state(self._default_state_dict(), backend)

    async def _call_maybe_async(self, fn: Callable[[], Awaitable[T] | T]) -> T:
        out = fn()
        if inspect.isawaitable(out):
            return await out
        return out

    async def execute(
        self,
        primary_fn: Callable[[], Awaitable[T] | T],
        *,
        level1_fallback_fn: Optional[Callable[[], Awaitable[T] | T]] = None,
        level2_degraded_fn: Optional[Callable[[str], Awaitable[T] | T]] = None,
    ) -> CircuitExecutionResult:
        """
        Executes `primary_fn` protected by the Semantic Circuit Breaker.
        - If circuit is OPEN: skips `primary_fn` immediately and uses Level 1/Level 2 fallback.
        - If `primary_fn` fails: records infra failure, tries `level1_fallback_fn`,
          then `level2_degraded_fn`.
        """
        if self.allow_request():
            try:
                value = await self._call_maybe_async(primary_fn)
                state = self.record_success()
                return CircuitExecutionResult(
                    value=value,
                    source="primary",
                    circuit_state=state,
                )
            except Exception as primary_exc:
                reason = f"{type(primary_exc).__name__}: {primary_exc}"
                state = self.record_infra_failure(reason)
                return await self._run_fallbacks(
                    reason=reason,
                    circuit_state=state,
                    level1_fallback_fn=level1_fallback_fn,
                    level2_degraded_fn=level2_degraded_fn,
                    original_exc=primary_exc,
                )

        snap = self.snapshot()
        retry_after = max(0.0, snap.opened_until - self._clock())
        reason = snap.last_failure_reason or "Circuit OPEN"
        return await self._run_fallbacks(
            reason=reason,
            circuit_state=snap.state,
            level1_fallback_fn=level1_fallback_fn,
            level2_degraded_fn=level2_degraded_fn,
            original_exc=CircuitOpenError(self.name, reason, retry_after),
        )

    async def _run_fallbacks(
        self,
        *,
        reason: str,
        circuit_state: CircuitState,
        level1_fallback_fn: Optional[Callable[[], Awaitable[T] | T]],
        level2_degraded_fn: Optional[Callable[[str], Awaitable[T] | T]],
        original_exc: Exception,
    ) -> CircuitExecutionResult:
        if level1_fallback_fn is not None:
            try:
                value = await self._call_maybe_async(level1_fallback_fn)
                return CircuitExecutionResult(
                    value=value,
                    source="level1_fallback",
                    circuit_state=circuit_state,
                )
            except Exception as fb_exc:
                reason = f"{reason} | Level1 fallback failed: {fb_exc}"
                logger.warning("Level 1 fallback failed on '%s': %s", self.name, fb_exc)

        if level2_degraded_fn is not None:
            degraded_val = level2_degraded_fn(reason)
            if inspect.isawaitable(degraded_val):
                degraded_val = await degraded_val
            return CircuitExecutionResult(
                value=degraded_val,
                source="level2_degraded",
                circuit_state=circuit_state,
            )

        raise original_exc


llm_circuit_breaker = SemanticCircuitBreaker(name="gemini_primary")
