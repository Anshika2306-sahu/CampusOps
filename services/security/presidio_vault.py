"""
Reversible PII Vault (Step 9 - Layer 1 Privacy Protection).

Dual-Mode Detection:
1. Primary (`presidio`): Microsoft Presidio `AnalyzerEngine` configured with `en_core_web_sm`
   and custom Indian `PatternRecognizer`s for Aadhaar, PAN, IFSC, Bank Account, and Phone.
2. Fallback (`regex_fallback`): Zero-dependency deterministic Indian PII engine when
   `presidio-analyzer` is not installed in the active Python environment.

Storage:
- User- and session-scoped key `pii_vault:{user_id}:{session_id}` in Redis with `TTL=300s`,
  isolated from `chat_session:{session_id}` memory keys, with a thread-safe in-memory TTL fallback.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import redis
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_VAULT_TTL_SECONDS = 300
_REDIS_RETRY_COOLDOWN_SEC = 30.0

_ENTITY_TO_TAG: dict[str, str] = {
    "IN_AADHAAR": "AADHAAR",
    "IN_PAN": "PAN",
    "IN_IFSC": "IFSC",
    "IN_BANK_ACCOUNT": "BANK_ACC",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
}

_ENTITY_PRIORITY: dict[str, int] = {
    "IN_AADHAAR": 100,
    "IN_BANK_ACCOUNT": 95,
    "IN_PAN": 90,
    "IN_IFSC": 85,
    "EMAIL_ADDRESS": 80,
    "PHONE_NUMBER": 70,
}

_HIGH_RISK_TAGS = {"AADHAAR", "PAN", "BANK_ACC"}

# Exclusions so roll numbers, course codes, or existing tokens are never flagged as PII
_EXCLUSION_PATTERNS = (
    re.compile(r"\b\d{4}[A-Za-z]{2,6}\d{3,5}\b"),  # e.g. 2024KUEC2072
    re.compile(r"\b\d{2}[A-Za-z]{2,5}\d{3,4}\b"),  # e.g. 22BCS042
    re.compile(r"\bSTU\d{2,5}\b", re.IGNORECASE),
    re.compile(r"<[A-Z_]+_\d+>"),
)

_AADHAAR_RE = re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_BANK_ACCOUNT_RE = re.compile(
    r"(?i)(?:account|acct|a/c)\s*(?:no\.?|number|#|:)?\s*[:=-]?\s*(\d{9,18})\b"
)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_TOKEN_RE = re.compile(r"<(AADHAAR|PAN|IFSC|BANK_ACC|PHONE|EMAIL)_(\d+)>")


@dataclass(frozen=True)
class PIISpan:
    entity_type: str
    start: int
    end: int
    score: float


@dataclass(frozen=True)
class RedactionResult:
    masked_text: str
    entities_found: dict[str, int]
    detector_mode: str
    vault_backend: str


def _overlaps(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _is_excluded_span(text: str, start: int, end: int) -> bool:
    for pat in _EXCLUSION_PATTERNS:
        for match in pat.finditer(text):
            if _overlaps(start, end, match.start(), match.end()):
                return True
    return False


def _mask_last4(tag: str, original: str) -> str:
    if tag == "AADHAAR":
        digits = re.sub(r"\D", "", original)
        return f"XXXX-XXXX-{digits[-4:]}" if len(digits) >= 4 else "XXXX"
    if tag == "PAN":
        cleaned = original.strip()
        return f"XXXXXX{cleaned[-4:]}" if len(cleaned) >= 4 else "XXXX"
    if tag == "BANK_ACC":
        digits = re.sub(r"\D", "", original)
        return f"{'X' * max(len(digits) - 4, 4)}{digits[-4:]}" if len(digits) >= 4 else "XXXX"
    return original


def _resolve_overlaps(spans: list[PIISpan], text: str) -> list[PIISpan]:
    filtered = [s for s in spans if not _is_excluded_span(text, s.start, s.end)]
    filtered.sort(
        key=lambda s: (_ENTITY_PRIORITY.get(s.entity_type, 0), s.end - s.start, s.score),
        reverse=True,
    )
    chosen: list[PIISpan] = []
    for span in filtered:
        if any(_overlaps(span.start, span.end, c.start, c.end) for c in chosen):
            continue
        chosen.append(span)
    chosen.sort(key=lambda s: s.start)
    return chosen


def _detect_with_regex(text: str) -> list[PIISpan]:
    spans: list[PIISpan] = []
    for m in _AADHAAR_RE.finditer(text):
        spans.append(PIISpan("IN_AADHAAR", m.start(), m.end(), 0.90))
    for m in _PAN_RE.finditer(text):
        spans.append(PIISpan("IN_PAN", m.start(), m.end(), 0.95))
    for m in _IFSC_RE.finditer(text):
        spans.append(PIISpan("IN_IFSC", m.start(), m.end(), 0.90))
    for m in _BANK_ACCOUNT_RE.finditer(text):
        spans.append(PIISpan("IN_BANK_ACCOUNT", m.start(1), m.end(1), 0.92))
    for m in _PHONE_RE.finditer(text):
        spans.append(PIISpan("PHONE_NUMBER", m.start(), m.end(), 0.85))
    for m in _EMAIL_RE.finditer(text):
        spans.append(PIISpan("EMAIL_ADDRESS", m.start(), m.end(), 0.95))
    return _resolve_overlaps(spans, text)


def _build_presidio_analyzer() -> Optional[Any]:
    """
    Initializes Microsoft Presidio AnalyzerEngine using `en_core_web_sm`
    and custom Indian PII PatternRecognizers when installed.
    """
    try:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        nlp_config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
        nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()
        engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

        recognizers = [
            PatternRecognizer(
                supported_entity="IN_AADHAAR",
                patterns=[Pattern("in_aadhaar", _AADHAAR_RE.pattern, 0.90)],
                context=["aadhaar", "aadhar", "uidai", "uid"],
            ),
            PatternRecognizer(
                supported_entity="IN_PAN",
                patterns=[Pattern("in_pan", _PAN_RE.pattern, 0.95)],
                context=["pan", "permanent account"],
            ),
            PatternRecognizer(
                supported_entity="IN_IFSC",
                patterns=[Pattern("in_ifsc", _IFSC_RE.pattern, 0.90)],
                context=["ifsc", "bank", "branch"],
            ),
            PatternRecognizer(
                supported_entity="IN_BANK_ACCOUNT",
                patterns=[Pattern("in_bank_account", _BANK_ACCOUNT_RE.pattern, 0.92)],
                context=["account", "bank", "acct", "a/c"],
            ),
            PatternRecognizer(
                supported_entity="PHONE_NUMBER",
                patterns=[Pattern("in_mobile", _PHONE_RE.pattern, 0.85)],
                context=["phone", "mobile", "call", "contact", "whatsapp"],
            ),
        ]
        for rec in recognizers:
            engine.registry.add_recognizer(rec)

        logger.info("PresidioVault initialized with Microsoft Presidio (en_core_web_sm).")
        return engine
    except Exception as exc:
        logger.info("Microsoft Presidio unavailable (%s); using deterministic Indian PII fallback.", exc)
        return None


class PresidioVault:
    """
    Reversible PII anonymizer and session-scoped vault backed by Redis (`TTL=300s`)
    with automatic in-memory TTL fallback.
    """

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_VAULT_TTL_SECONDS,
        redis_url: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        enable_presidio: bool = True,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._memory_vault: dict[str, tuple[float, dict[str, Any]]] = {}

        self._analyzer = _build_presidio_analyzer() if enable_presidio else None
        self.detector_mode = "presidio" if self._analyzer is not None else "regex_fallback"

        resolved_url = redis_url or os.getenv("REDIS_URL") or os.getenv("UPSTASH_REDIS_URL")
        self._redis_client: Optional[redis.Redis] = None
        self._redis_disabled_until = 0.0
        if resolved_url:
            try:
                self._redis_client = redis.Redis.from_url(
                    resolved_url,
                    decode_responses=True,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                )
            except Exception as exc:
                logger.warning("PresidioVault Redis init failed (%s); using memory vault.", exc)

    @staticmethod
    def _vault_key(session_id: str, user_id: Optional[str]) -> str:
        owner = (user_id or "ANONYMOUS").strip().upper()
        sess = session_id.strip()
        return f"pii_vault:{owner}:{sess}"

    def _detect_spans(self, text: str) -> list[PIISpan]:
        if self._analyzer is None:
            return _detect_with_regex(text)

        target_entities = list(_ENTITY_TO_TAG.keys())
        results = self._analyzer.analyze(text=text, language="en", entities=target_entities)

        spans: list[PIISpan] = []
        for res in results:
            start, end = res.start, res.end
            if res.entity_type == "IN_BANK_ACCOUNT":
                sub = text[start:end]
                m = _BANK_ACCOUNT_RE.search(sub)
                if m:
                    start, end = start + m.start(1), start + m.end(1)
            spans.append(PIISpan(res.entity_type, start, end, float(res.score)))

        return _resolve_overlaps(spans, text)

    def _load_vault(self, key: str) -> tuple[dict[str, Any], str]:
        now = self._clock()
        if self._redis_client is not None and now >= self._redis_disabled_until:
            try:
                raw = self._redis_client.get(key)
                if raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and isinstance(parsed.get("tokens"), dict):
                        return parsed, "redis"
                return {"tokens": {}, "reverse": {}, "counters": {}}, "redis"
            except Exception as exc:
                logger.warning("PresidioVault Redis read failed (%s); backing off to memory.", exc)
                self._redis_disabled_until = now + _REDIS_RETRY_COOLDOWN_SEC

        with self._lock:
            entry = self._memory_vault.get(key)
            if entry is not None:
                expires_at, payload = entry
                if now < expires_at:
                    return payload, "memory"
                self._memory_vault.pop(key, None)
        return {"tokens": {}, "reverse": {}, "counters": {}}, "memory"

    def _save_vault(self, key: str, payload: dict[str, Any]) -> str:
        now = self._clock()
        if self._redis_client is not None and now >= self._redis_disabled_until:
            try:
                self._redis_client.setex(key, self.ttl_seconds, json.dumps(payload))
                return "redis"
            except Exception as exc:
                logger.warning("PresidioVault Redis write failed (%s); backing off to memory.", exc)
                self._redis_disabled_until = now + _REDIS_RETRY_COOLDOWN_SEC

        with self._lock:
            self._memory_vault[key] = (now + self.ttl_seconds, payload)
        return "memory"

    def redact(
        self,
        text: str,
        session_id: str,
        user_id: Optional[str] = None,
    ) -> RedactionResult:
        """
        Replaces raw PII entities with reversible session-scoped tokens (`<AADHAAR_1>`,
        `<PHONE_1>`, etc.) and persists the mapping with `TTL=300s`.
        """
        spans = self._detect_spans(text)
        key = self._vault_key(session_id=session_id, user_id=user_id)
        if not spans:
            return RedactionResult(
                masked_text=text,
                entities_found={},
                detector_mode=self.detector_mode,
                vault_backend="none",
            )

        vault_data, _ = self._load_vault(key)
        tokens: dict[str, str] = dict(vault_data.get("tokens", {}))
        reverse: dict[str, str] = dict(vault_data.get("reverse", {}))
        counters: dict[str, int] = dict(vault_data.get("counters", {}))

        entities_found: dict[str, int] = {}
        pieces: list[str] = []
        cursor = 0

        for span in spans:
            pieces.append(text[cursor : span.start])
            raw_val = text[span.start : span.end]
            tag = _ENTITY_TO_TAG.get(span.entity_type, "PII")

            existing_token = reverse.get(raw_val)
            if existing_token and existing_token.startswith(f"<{tag}_"):
                token = existing_token
            else:
                next_idx = int(counters.get(tag, 0)) + 1
                counters[tag] = next_idx
                token = f"<{tag}_{next_idx}>"
                tokens[token] = raw_val
                reverse[raw_val] = token

            entities_found[tag] = entities_found.get(tag, 0) + 1
            pieces.append(token)
            cursor = span.end

        pieces.append(text[cursor:])
        masked_text = "".join(pieces)

        backend = self._save_vault(
            key,
            {
                "owner_user_id": (user_id or "ANONYMOUS").strip().upper(),
                "tokens": tokens,
                "reverse": reverse,
                "counters": counters,
            },
        )
        return RedactionResult(
            masked_text=masked_text,
            entities_found=entities_found,
            detector_mode=self.detector_mode,
            vault_backend=backend,
        )

    def deanonymize(
        self,
        text: str,
        session_id: str,
        user_id: Optional[str] = None,
        mask_high_risk: bool = True,
    ) -> str:
        """
        Restores session-scoped PII tokens for the matching authenticated owner.
        High-risk tokens (`AADHAAR`, `PAN`, `BANK_ACC`) restore in last-4 masked format
        by default (`XXXX-XXXX-0123`) unless `mask_high_risk=False`.
        """
        if "<" not in text:
            return text

        key = self._vault_key(session_id=session_id, user_id=user_id)
        vault_data, _ = self._load_vault(key)
        tokens: dict[str, str] = vault_data.get("tokens", {})
        if not tokens:
            return text

        expected_owner = (user_id or "ANONYMOUS").strip().upper()
        if vault_data.get("owner_user_id") and vault_data.get("owner_user_id") != expected_owner:
            return text

        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            tag = match.group(1)
            original = tokens.get(token)
            if original is None:
                return token
            if mask_high_risk and tag in _HIGH_RISK_TAGS:
                return _mask_last4(tag, original)
            return original

        return _TOKEN_RE.sub(_replace, text)

    def clear_session(self, session_id: str, user_id: Optional[str] = None) -> None:
        key = self._vault_key(session_id=session_id, user_id=user_id)
        if self._redis_client is not None and self._clock() >= self._redis_disabled_until:
            try:
                self._redis_client.delete(key)
            except Exception:
                pass
        with self._lock:
            self._memory_vault.pop(key, None)


def _get_shared_presidio_vault() -> PresidioVault:
    attr = "_campusops_shared_presidio_vault"
    existing = getattr(sys, attr, None)
    if existing is None:
        existing = PresidioVault()
        setattr(sys, attr, existing)
    return existing


presidio_vault = _get_shared_presidio_vault()
