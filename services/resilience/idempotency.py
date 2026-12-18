"""
Step 10 — Problem 1: Idempotency Engine (Redis Atomic Lock + SQLite Fallback).

Prevents duplicate state mutations caused by:
- User double-clicks / client network retries
- LLM agent tool-calling retry loops

Key design properties:
1. User- & scope-isolated keys (`idemp:{user_id}:{scope}:{key}`) so User B cannot
   collide with or read User A's cached idempotent response.
2. Deterministic fallback key: `sha256(user_id + scope + canonical_args + 5_min_bucket)`
   when no explicit `Idempotency-Key` header is supplied by an internal tool call.
3. Payload-hash verification: reusing the same `Idempotency-Key` with a different
   request payload raises `IdempotencyPayloadMismatchError` (HTTP 422).
4. In-flight concurrency guard: a concurrent duplicate while the first request is
   still executing raises `IdempotencyConflictError` (HTTP 409).
5. Failure release: if the wrapped operation raises an unhandled exception before
   completing, the lock is released so legitimate retries can proceed.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, TypeVar

import redis
from dotenv import load_dotenv
from fastapi import HTTPException, Request, Response, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

if __package__ and __package__.startswith("campusops."):
    from campusops.database import SessionLocal
    from campusops.models.resilience import IdempotencyRecord
else:
    try:
        from database import SessionLocal
        from models.resilience import IdempotencyRecord
    except ImportError:
        from campusops.database import SessionLocal
        from campusops.models.resilience import IdempotencyRecord

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_IDEMPOTENCY_TTL_SECONDS = 300  # 5 minutes
_REDIS_RETRY_COOLDOWN_SEC = 30.0
T = TypeVar("T")


class IdempotencyError(HTTPException):
    """Base HTTP-aware exception for idempotency failures."""


class MissingIdempotencyKeyError(IdempotencyError):
    def __init__(self, scope: str) -> None:
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "MISSING_IDEMPOTENCY_KEY",
                "message": f"Header 'Idempotency-Key' is required for state-mutating action '{scope}'.",
            },
        )


class IdempotencyConflictError(IdempotencyError):
    def __init__(self, idempotency_key: str, scope: str) -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "IDEMPOTENCY_IN_PROGRESS",
                "message": (
                    f"A request with Idempotency-Key '{idempotency_key}' for '{scope}' "
                    "is already in progress. Please retry shortly."
                ),
            },
        )


class IdempotencyPayloadMismatchError(IdempotencyError):
    def __init__(self, idempotency_key: str, scope: str) -> None:
        super().__init__(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            detail={
                "error": "IDEMPOTENCY_PAYLOAD_MISMATCH",
                "message": (
                    f"Idempotency-Key '{idempotency_key}' for '{scope}' was already used "
                    "with a different request payload."
                ),
            },
        )


@dataclass(frozen=True)
class IdempotencyResult:
    response: Any
    status_code: int
    replayed: bool
    idempotency_key: str
    scoped_key: str
    backend: str  # "redis" | "sqlite"


def canonicalize_payload(payload: Any) -> str:
    """Produces a deterministic JSON string regardless of dict key order."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_request_hash(payload: Any) -> str:
    """SHA-256 digest of the canonicalized request/argument payload."""
    return hashlib.sha256(canonicalize_payload(payload).encode("utf-8")).hexdigest()


def build_deterministic_key(
    user_id: str,
    scope: str,
    payload: Any,
    bucket_seconds: int = DEFAULT_IDEMPOTENCY_TTL_SECONDS,
    now: Optional[float] = None,
) -> str:
    """
    Generates a deterministic idempotency key:
    `sha256(user_id + scope + canonical_args + time_bucket)`.
    """
    ts = time.time() if now is None else now
    bucket = int(ts // max(1, bucket_seconds))
    raw = f"{user_id}|{scope}|{canonicalize_payload(payload)}|{bucket}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _make_scoped_key(user_id: str, scope: str, idempotency_key: str) -> str:
    clean_user = (user_id or "anonymous").strip()
    clean_scope = scope.strip()
    clean_key = idempotency_key.strip()
    # Keep within VARCHAR(255) column bounds safely
    raw = f"idemp:{clean_user}:{clean_scope}:{clean_key}"
    if len(raw) <= 250:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"idemp:{clean_user[:40]}:{clean_scope[:40]}:{digest}"


class IdempotencyManager:
    """
    Atomic idempotency store supporting Redis (SET NX EX) with automatic
    persistent SQLite/SQLAlchemy fallback.
    """

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_IDEMPOTENCY_TTL_SECONDS,
        redis_url: Optional[str] = None,
        session_factory: sessionmaker = SessionLocal,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self._session_factory = session_factory
        self._clock = clock or time.time
        self._db_lock = threading.Lock()
        self._redis_retry_after = 0.0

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
                logger.warning("Idempotency Redis init failed, using SQLite fallback: %s", exc)
                self._redis_client = None

    def _active_redis(self) -> Optional[redis.Redis]:
        if not self._redis_client:
            return None
        if self._clock() < self._redis_retry_after:
            return None
        return self._redis_client

    def _mark_redis_down(self, exc: Exception) -> None:
        logger.warning("Idempotency Redis unavailable (%s); falling back to SQLite.", exc)
        self._redis_retry_after = self._clock() + _REDIS_RETRY_COOLDOWN_SEC

    # ------------------------------------------------------------------
    # Low-level Acquire / Complete / Release (Redis + SQLite fallback)
    # ------------------------------------------------------------------

    def _acquire_redis(
        self,
        scoped_key: str,
        idempotency_key: str,
        scope: str,
        request_hash: str,
        ttl: int,
    ) -> Optional[tuple[Optional[IdempotencyResult], str]]:
        """
        Returns (cached_result_or_None, "redis") if Redis handled it,
        or None if Redis is unavailable and caller should fall back to SQLite.
        """
        client = self._active_redis()
        if client is None:
            return None

        in_progress_payload = json.dumps(
            {"status": "in_progress", "request_hash": request_hash}
        )
        try:
            acquired = client.set(scoped_key, in_progress_payload, nx=True, ex=ttl)
            if acquired:
                return (None, "redis")

            existing_raw = client.get(scoped_key)
            if not existing_raw:
                # Expired between SET NX and GET; retry acquire once
                if client.set(scoped_key, in_progress_payload, nx=True, ex=ttl):
                    return (None, "redis")
                raise IdempotencyConflictError(idempotency_key, scope)

            existing = json.loads(existing_raw)
            if existing.get("request_hash") != request_hash:
                raise IdempotencyPayloadMismatchError(idempotency_key, scope)

            if existing.get("status") == "in_progress":
                raise IdempotencyConflictError(idempotency_key, scope)

            return (
                IdempotencyResult(
                    response=existing.get("response"),
                    status_code=int(existing.get("status_code", 200)),
                    replayed=True,
                    idempotency_key=idempotency_key,
                    scoped_key=scoped_key,
                    backend="redis",
                ),
                "redis",
            )
        except IdempotencyError:
            raise
        except Exception as exc:
            self._mark_redis_down(exc)
            return None

    def _acquire_sqlite(
        self,
        scoped_key: str,
        user_id: str,
        scope: str,
        idempotency_key: str,
        request_hash: str,
        ttl: int,
    ) -> tuple[Optional[IdempotencyResult], str]:
        now = self._clock()
        with self._db_lock:
            for _attempt in range(2):
                db = self._session_factory()
                try:
                    # Clean expired entry if one exists for this key
                    existing = (
                        db.query(IdempotencyRecord)
                        .filter(IdempotencyRecord.scoped_key == scoped_key)
                        .first()
                    )
                    if existing is not None:
                        if existing.expires_at <= now:
                            db.delete(existing)
                            db.commit()
                        else:
                            if existing.request_hash != request_hash:
                                raise IdempotencyPayloadMismatchError(idempotency_key, scope)
                            if existing.status == "in_progress":
                                raise IdempotencyConflictError(idempotency_key, scope)
                            cached_resp = (
                                json.loads(existing.response_json)
                                if existing.response_json is not None
                                else None
                            )
                            return (
                                IdempotencyResult(
                                    response=cached_resp,
                                    status_code=int(existing.status_code),
                                    replayed=True,
                                    idempotency_key=idempotency_key,
                                    scoped_key=scoped_key,
                                    backend="sqlite",
                                ),
                                "sqlite",
                            )

                    record = IdempotencyRecord(
                        scoped_key=scoped_key,
                        user_id=user_id,
                        scope=scope,
                        idempotency_key=idempotency_key,
                        request_hash=request_hash,
                        status="in_progress",
                        response_json=None,
                        status_code=200,
                        created_at=now,
                        expires_at=now + ttl,
                    )
                    db.add(record)
                    db.commit()
                    return (None, "sqlite")
                except IntegrityError:
                    db.rollback()
                    # Another worker raced ahead; re-read on next loop iteration
                finally:
                    db.close()

        raise IdempotencyConflictError(idempotency_key, scope)

    def _complete(
        self,
        backend: str,
        scoped_key: str,
        request_hash: str,
        response_data: Any,
        status_code: int,
        ttl: int,
    ) -> None:
        serialized = json.dumps(response_data, default=str)
        if backend == "redis":
            client = self._active_redis()
            if client is not None:
                try:
                    payload = json.dumps(
                        {
                            "status": "completed",
                            "request_hash": request_hash,
                            "status_code": status_code,
                            "response": json.loads(serialized),
                        }
                    )
                    client.set(scoped_key, payload, ex=ttl)
                    return
                except Exception as exc:
                    self._mark_redis_down(exc)

        now = self._clock()
        with self._db_lock:
            db = self._session_factory()
            try:
                rec = (
                    db.query(IdempotencyRecord)
                    .filter(IdempotencyRecord.scoped_key == scoped_key)
                    .first()
                )
                if rec is not None:
                    rec.status = "completed"
                    rec.response_json = serialized
                    rec.status_code = int(status_code)
                    rec.expires_at = now + ttl
                    db.commit()
            finally:
                db.close()

    def _release(self, backend: str, scoped_key: str) -> None:
        if backend == "redis":
            client = self._active_redis()
            if client is not None:
                try:
                    client.delete(scoped_key)
                except Exception as exc:
                    self._mark_redis_down(exc)

        with self._db_lock:
            db = self._session_factory()
            try:
                rec = (
                    db.query(IdempotencyRecord)
                    .filter(
                        IdempotencyRecord.scoped_key == scoped_key,
                        IdempotencyRecord.status == "in_progress",
                    )
                    .first()
                )
                if rec is not None:
                    db.delete(rec)
                    db.commit()
            finally:
                db.close()

    # ------------------------------------------------------------------
    # Public Sync & Async Execution APIs
    # ------------------------------------------------------------------

    def _resolve_key_and_hash(
        self,
        user_id: str,
        scope: str,
        payload: Any,
        idempotency_key: Optional[str],
        ttl: int,
    ) -> tuple[str, str, str]:
        resolved_key = (
            idempotency_key.strip()
            if idempotency_key and idempotency_key.strip()
            else build_deterministic_key(
                user_id=user_id,
                scope=scope,
                payload=payload,
                bucket_seconds=ttl,
                now=self._clock(),
            )
        )
        scoped_key = _make_scoped_key(user_id, scope, resolved_key)
        request_hash = compute_request_hash(payload)
        return resolved_key, scoped_key, request_hash

    def _acquire(
        self,
        user_id: str,
        scope: str,
        resolved_key: str,
        scoped_key: str,
        request_hash: str,
        ttl: int,
    ) -> tuple[Optional[IdempotencyResult], str]:
        redis_outcome = self._acquire_redis(
            scoped_key=scoped_key,
            idempotency_key=resolved_key,
            scope=scope,
            request_hash=request_hash,
            ttl=ttl,
        )
        if redis_outcome is not None:
            return redis_outcome
        return self._acquire_sqlite(
            scoped_key=scoped_key,
            user_id=user_id,
            scope=scope,
            idempotency_key=resolved_key,
            request_hash=request_hash,
            ttl=ttl,
        )

    def execute(
        self,
        *,
        user_id: str,
        scope: str,
        payload: Any,
        fn: Callable[[], T],
        idempotency_key: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        status_code: int = 200,
    ) -> IdempotencyResult:
        """Executes a synchronous callable idempotently."""
        ttl = ttl_seconds or self.ttl_seconds
        resolved_key, scoped_key, request_hash = self._resolve_key_and_hash(
            user_id, scope, payload, idempotency_key, ttl
        )
        cached, backend = self._acquire(
            user_id, scope, resolved_key, scoped_key, request_hash, ttl
        )
        if cached is not None:
            return cached

        try:
            output = fn()
        except Exception:
            self._release(backend, scoped_key)
            raise

        self._complete(backend, scoped_key, request_hash, output, status_code, ttl)
        return IdempotencyResult(
            response=output,
            status_code=status_code,
            replayed=False,
            idempotency_key=resolved_key,
            scoped_key=scoped_key,
            backend=backend,
        )

    async def execute_async(
        self,
        *,
        user_id: str,
        scope: str,
        payload: Any,
        fn: Callable[[], Awaitable[T] | T],
        idempotency_key: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        status_code: int = 200,
    ) -> IdempotencyResult:
        """Executes an async (or sync) callable idempotently."""
        ttl = ttl_seconds or self.ttl_seconds
        resolved_key, scoped_key, request_hash = self._resolve_key_and_hash(
            user_id, scope, payload, idempotency_key, ttl
        )
        cached, backend = self._acquire(
            user_id, scope, resolved_key, scoped_key, request_hash, ttl
        )
        if cached is not None:
            return cached

        try:
            maybe_coro = fn()
            output = await maybe_coro if inspect.isawaitable(maybe_coro) else maybe_coro
        except Exception:
            self._release(backend, scoped_key)
            raise

        self._complete(backend, scoped_key, request_hash, output, status_code, ttl)
        return IdempotencyResult(
            response=output,
            status_code=status_code,
            replayed=False,
            idempotency_key=resolved_key,
            scoped_key=scoped_key,
            backend=backend,
        )

    def clear_all_sqlite(self) -> int:
        """Utility for test cleanup in SQLite."""
        with self._db_lock:
            db = self._session_factory()
            try:
                deleted = db.query(IdempotencyRecord).delete()
                db.commit()
                return int(deleted)
            finally:
                db.close()


idempotency_manager = IdempotencyManager()


def idempotent_tool(
    scope: str,
    *,
    ttl_seconds: int = DEFAULT_IDEMPOTENCY_TTL_SECONDS,
    user_id_arg: str = "user_id",
    key_arg: str = "idempotency_key",
    manager: Optional[IdempotencyManager] = None,
):
    """
    Decorator for state-mutating MCP tools / service actions.
    Binds arguments deterministically so LLM retry loops within `ttl_seconds`
    replay the cached result without mutating state twice.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(func)
        target_manager = manager or idempotency_manager

        def _extract_context(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, Optional[str], dict[str, Any]]:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            user_id = str(arguments.get(user_id_arg, "system"))
            explicit_key = arguments.pop(key_arg, None)
            return user_id, explicit_key, arguments

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                user_id, explicit_key, payload = _extract_context(args, kwargs)
                res = await target_manager.execute_async(
                    user_id=user_id,
                    scope=scope,
                    payload=payload,
                    fn=lambda: func(*args, **kwargs),
                    idempotency_key=explicit_key,
                    ttl_seconds=ttl_seconds,
                )
                return res.response

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            user_id, explicit_key, payload = _extract_context(args, kwargs)
            res = target_manager.execute(
                user_id=user_id,
                scope=scope,
                payload=payload,
                fn=lambda: func(*args, **kwargs),
                idempotency_key=explicit_key,
                ttl_seconds=ttl_seconds,
            )
            return res.response

        return sync_wrapper

    return decorator


async def run_idempotent_http(
    *,
    request: Request,
    response: Response,
    user_id: str,
    scope: str,
    payload: Any,
    fn: Callable[[], Awaitable[T] | T],
    require_header: bool = True,
    ttl_seconds: int = DEFAULT_IDEMPOTENCY_TTL_SECONDS,
    status_code: int = 200,
    manager: Optional[IdempotencyManager] = None,
) -> Any:
    """
    FastAPI route helper for state-mutating HTTP endpoints.
    Reads `Idempotency-Key` header, executes `fn` at most once, and sets
    `X-Idempotency-Key` + `X-Idempotency-Replayed` response headers.
    """
    header_key = request.headers.get("Idempotency-Key")
    if require_header and (not header_key or not header_key.strip()):
        raise MissingIdempotencyKeyError(scope)

    target_manager = manager or idempotency_manager
    result = await target_manager.execute_async(
        user_id=user_id,
        scope=scope,
        payload=payload,
        fn=fn,
        idempotency_key=header_key,
        ttl_seconds=ttl_seconds,
        status_code=status_code,
    )
    response.status_code = result.status_code
    response.headers["X-Idempotency-Key"] = result.idempotency_key
    response.headers["X-Idempotency-Replayed"] = "true" if result.replayed else "false"
    return result.response
