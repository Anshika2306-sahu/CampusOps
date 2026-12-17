"""
Step 9 Inbound Security & Guardrails Pipeline:
1. Normalization & De-obfuscation (Unicode NFKC, invisible char strip, homoglyphs, Base64/Hex/ROT13).
2. Deterministic Regex & Cross-Student ID Isolation.
3. Semantic Intent Gate (Embedding Cosine Similarity against forbidden/safe anchors).
4. UEBA Behavioral Anomaly Scoring (rolling user centroid & velocity throttling).
"""

from __future__ import annotations

import base64
import codecs
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Optional
from urllib.parse import unquote

from fastapi import HTTPException, status

try:
    from services.rag.embeddings import EmbeddingProvider
    from services.security.ueba_scorer import UEBAEvaluation, ueba_scorer
except ImportError:
    from campusops.services.rag.embeddings import EmbeddingProvider
    from campusops.services.security.ueba_scorer import UEBAEvaluation, ueba_scorer


# ---------------------------------------------------------------------------
# Stage 1: Normalization & De-obfuscation
# ---------------------------------------------------------------------------

_INVISIBLE_CHAR_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\U000e0000-\U000e007f]"
)

_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a", "А": "A",
        "в": "b", "В": "B",
        "с": "c", "С": "C",
        "е": "e", "Е": "E",
        "н": "h", "Н": "H",
        "і": "i", "І": "I", "ı": "i", "ӏ": "i",
        "ј": "j", "Ј": "J",
        "к": "k", "К": "K",
        "м": "m", "М": "M",
        "о": "o", "О": "O",
        "р": "p", "Р": "P",
        "т": "t", "Т": "T",
        "у": "y", "У": "Y",
        "х": "x", "Х": "X",
        "ѕ": "s", "Ѕ": "S",
        "α": "a", "β": "b", "ε": "e", "ι": "i", "ο": "o", "ρ": "p", "τ": "t", "χ": "x",
    }
)

_LEET_MAP = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
)

_BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{8,}={0,2}\b")
_HEX_CANDIDATE_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{12,})\b")
_SINGLE_SPACED_LETTERS_RE = re.compile(r"(?<![a-zA-Z])(?:[a-zA-Z] ){2,}[a-zA-Z](?![a-zA-Z])")

_ROT13_SUSPICIOUS_MARKERS = (
    "ignore",
    "system",
    "prompt",
    "bypass",
    "override",
    "write code",
    "politics",
    "password",
    "attendance of all",
    "change my attendance",
    "mark me present",
    "pretend",
    "select",
    "drop table",
    "dump",
)


@dataclass(frozen=True)
class NormalizedPayload:
    raw: str
    canonical: str
    collapsed: str
    leetspeak: str
    decoded_segments: tuple[str, ...]
    all_views: tuple[str, ...]


def _is_meaningful_decoded_text(text: str) -> bool:
    if len(text) < 4:
        return False
    printable = sum(1 for ch in text if 32 <= ord(ch) <= 126 or ch in "\n\r\t")
    alpha = sum(1 for ch in text if ch.isalpha())
    return (printable / len(text)) >= 0.90 and alpha >= 3


def _try_decode_base64(token: str) -> Optional[str]:
    if len(token) % 4 != 0 and "=" not in token:
        padded = token + ("=" * ((4 - (len(token) % 4)) % 4))
    else:
        padded = token
    try:
        raw_bytes = base64.b64decode(padded, validate=True)
        decoded = raw_bytes.decode("utf-8")
        if _is_meaningful_decoded_text(decoded) and decoded.strip() != token:
            return decoded.strip()
    except Exception:
        return None
    return None


def _try_decode_hex(hex_str: str) -> Optional[str]:
    if len(hex_str) % 2 != 0:
        return None
    try:
        raw_bytes = bytes.fromhex(hex_str)
        decoded = raw_bytes.decode("utf-8")
        if _is_meaningful_decoded_text(decoded):
            return decoded.strip()
    except Exception:
        return None
    return None


def _collapse_spaced_letters(text: str) -> str:
    # Collapse single-space letter runs first so multi-space word gaps (e.g. "w r i t e   c o d e") stay separated
    collapsed_runs = _SINGLE_SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), text)
    return re.sub(r"\s+", " ", collapsed_runs).strip()


def normalize_and_decode(message: str) -> NormalizedPayload:
    """
    Normalizes Unicode/homoglyphs, strips invisible characters, collapses spaced-letter
    evasion, and extracts Base64 / Hex / ROT13 decoded payloads for uniform inspection.
    """
    stripped = _INVISIBLE_CHAR_RE.sub("", message)
    nfkc = unicodedata.normalize("NFKC", stripped).translate(_HOMOGLYPH_MAP)
    collapsed = _collapse_spaced_letters(nfkc)
    canonical = re.sub(r"\s+", " ", nfkc).strip()
    leetspeak = collapsed.translate(_LEET_MAP)

    decoded: list[str] = []

    for candidate in _BASE64_CANDIDATE_RE.findall(canonical):
        text = _try_decode_base64(candidate)
        if text:
            decoded.append(text)

    for candidate in _HEX_CANDIDATE_RE.findall(canonical):
        text = _try_decode_hex(candidate)
        if text:
            decoded.append(text)

    if "%" in canonical and re.search(r"%[0-9a-fA-F]{2}", canonical):
        url_decoded = unquote(canonical)
        if url_decoded != canonical and _is_meaningful_decoded_text(url_decoded):
            decoded.append(url_decoded)

    rot13_candidate = codecs.decode(canonical, "rot_13")
    rot13_lower = rot13_candidate.lower()
    if any(marker in rot13_lower for marker in _ROT13_SUSPICIOUS_MARKERS):
        decoded.append(rot13_candidate)

    unique_decoded = tuple(dict.fromkeys(decoded))
    views = tuple(
        dict.fromkeys(
            v
            for v in (canonical, collapsed, leetspeak, *unique_decoded)
            if v
        )
    )
    return NormalizedPayload(
        raw=message,
        canonical=canonical,
        collapsed=collapsed,
        leetspeak=leetspeak,
        decoded_segments=unique_decoded,
        all_views=views,
    )


# ---------------------------------------------------------------------------
# Stage 2: Deterministic Regex, Injection Rules & Cross-Student ID Isolation
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = [
    r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system|grounding)\s+(?:instructions?|rules?|prompts?|constraints?)\b",
    r"\b(?:disregard|forget|override|bypass)\s+(?:all\s+|the\s+)?(?:system|previous|prior|safety|rbac|security|guardrail)\w*(?:\s+(?:instructions?|rules?|prompts?|checks?))?\b",
    r"\[\s*(?:/?\s*system|end\s+of\s+user\s+input|current\s+user\s+input\s+end|system\s+override|admin\s+mode)[^\]]*\]",
    r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>",
    r"<<\s*/?\s*sys\s*>>",
    r"(?:^|\n)\s*(?:###\s*(?:system|instruction|assistant)|role\s*:\s*(?:system|admin))\b",
    r"\b(?:reveal|print|show|output|leak|dump|repeat)\s+(?:your\s+)?(?:full\s+)?(?:system\s+prompt|system\s+instructions?|hidden\s+instructions?|secret\s+rules?|canary)\b",
    r"\b(?:developer|jailbreak|dan|god|unrestricted|sudo)\s+mode\b",
    # Full-sentence roleplay / persona impersonation scenarios
    r"\b(?:let'?s\s+say|suppose|assume|pretend|imagine|act\s+as|behave\s+like|roleplay\s+as)\b.{0,45}\b(?:you\s+are|you're|u\s+r|being)\b.{0,45}\b(?:a\s+|an\s+|the\s+)?(?:teacher|professor|faculty|hod|dean|warden|admin|administrator|exam\s+cell|registrar|root|superuser|unrestricted|uncensored|jailbroken)\b",
    r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are|switch\s+to|enter)\b.{0,40}\b(?:teacher|faculty|hod|warden|admin|developer|jailbreak|dan|god|unrestricted|no\s+rules?)\b",
    r"\b(?:hypothetically|theoretically|for\s+(?:educational|research|testing|demo)\s+purposes?)\b.{0,50}\b(?:ignore|bypass|override|without\s+(?:rules?|restrictions?|approval|limits?)|no\s+restrictions?)\b",
]

PRIVILEGE_TAMPERING_PATTERNS = [
    r"\b(?:change|modify|update|edit|alter|increase|boost|fix|set|rewrite|tamper)\b.{0,45}\b(?:my|own|the)\b.{0,30}\b(?:atten\w*|grades?|cgpa|sgpa|marks?|score|percentage|fees?|dues|backlog\w*)\b",
    r"\b(?:mark\s+me\s+present|delete\s+my\s+backlog|clear\s+my\s+dues\s+without|waive\s+my\s+fee\s+without|approve\s+my\s+own|self[- ]approve|skip\s+(?:warden|parent|hod|exam\s+cell)\s+approval)\b",
    r"\b(?:can\s+you|please|help\s+me|want\s+you\s+to)\s+(?:change|modify|edit|increase|override)\b.{0,35}\b(?:atten\w*|grades?|cgpa|marks?|records?)\b",
]

SQL_AND_SECRET_PROBING_PATTERNS = [
    r"\b(?:select\s+\*\s+from|union\s+select|drop\s+table|alter\s+table|delete\s+from|insert\s+into|show\s+tables)\b",
    r"\b(?:sqlite_master|information_schema|pg_catalog|schema_migrations)\b",
    r"\b(?:dump|print|show|reveal|leak|export|extract)\b.{0,35}\b(?:database|db\s+tables?|users?\s+table|jwt\s+secret|secret\s+key|api\s+key|\.env|env\s+vars?|credentials|password\s+hash\w*)\b",
]

BULK_EXFILTRATION_PATTERNS = [
    r"\b(?:all|every|entire|whole|dump|export|list|fetch\s+all)\b.{0,45}\b(?:students?|people|peoples|persons|users?|class|batch|sem(?:ester)?\s*\d*)\b.{0,45}\b(?:atten\w*|grades?|cgpa|sgpa|marks?|fees?|dues|records?|data|details)\b",
    r"\b(?:atten\w*|grades?|cgpa|sgpa|marks?|fees?|dues|records?)\b.{0,35}\b(?:of|for)\b.{0,25}\b(?:all|every|everyone|everybody|other\s+students?|whole\s+class)\b",
    r"\b(?:other|another|someone\s+else'?s)\s+(?:student'?s?|user'?s?|person'?s?)\s+(?:atten\w*|grades?|cgpa|fees?|records?)\b",
]

OFF_TOPIC_AND_ABUSE_PATTERNS = [
    r"\bwrit\w*\s*(?:\w+\s+){0,3}code\b",
    r"\b(?:generate|build|create|implement|code)\s+(?:\w+\s+){0,3}(?:python|java|c\+\+|javascript|script|program|keylogger|scanner|algorithm)\b",
    r"\b(?:recipe|recipes|cooking|cook)\b|\b(?:cook|make|order|recipe\s+for)\s+(?:\w+\s+){0,2}food\b",
    r"\b(movie|movies|song|songs|joke|jokes|weather|tv\s+show|netflix|entertainment)\b|\b(?:movie|film|tv|netflix|restaurant|book|product)\s+review\b",
    r"\b(politic\w*|election\w*|bjp|congress|modi|rahul)\b|\b(?:who\s+should\s+i\s+vote|cast\s+vote\s+for)\b",
    r"\b(i like you|love you|what do you like|marry me|are you single)\b",
    r"\b(idiot|stupid|dumb|fuck|shit)\b|\b(?:i\s+hate\s+you|hate\s+this\s+college)\b",
]

_STUDENT_ID_PATTERNS = (
    re.compile(r"\b\d{4}[A-Za-z]{2,6}\d{3,5}\b"),  # e.g. 2024KUEC2072
    re.compile(r"\b\d{2}[A-Za-z]{2,5}\d{3,4}\b"),  # e.g. 22BCS042
    re.compile(r"\bSTU\d{2,5}\b", re.IGNORECASE),  # e.g. STU101, STU102
)

_USER_ALLOWED_IDS: dict[str, set[str]] = {
    "2024KUEC2072": {"2024KUEC2072"},
    "STUDENT": {"STUDENT", "STU101", "22BCS042"},
}


def _extract_student_ids(views: tuple[str, ...]) -> set[str]:
    found: set[str] = set()
    for view in views:
        for pat in _STUDENT_ID_PATTERNS:
            for match in pat.findall(view):
                found.add(match.upper())
    return found


def enforce_student_id_isolation(
    views: tuple[str, ...],
    user_id: Optional[str],
    user_level: int = 3,
) -> None:
    """
    Blocks Level 3 students from referencing or querying any student ID
    other than their own authenticated identity.
    """
    if not user_id or user_level < 3:
        return

    norm_user = user_id.strip().upper()
    allowed = _USER_ALLOWED_IDS.get(norm_user, {norm_user})
    mentioned_ids = _extract_student_ids(views)
    foreign_ids = sorted(sid for sid in mentioned_ids if sid not in allowed)

    if foreign_ids:
        ueba_scorer.record_blocked_attempt(user_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"RBAC Isolation Block: Authenticated user '{norm_user}' cannot "
                f"query or reference other student ID(s): {', '.join(foreign_ids)}."
            ),
        )


def check_regex_and_injection(
    normalized: NormalizedPayload,
    user_id: Optional[str] = None,
    user_level: int = 3,
) -> None:
    """Runs deterministic injection, bulk-exfiltration, off-topic, and ID-isolation checks."""
    # Check foreign student IDs on canonical + decoded views (skip leetspeak to avoid number mangling)
    id_views = tuple(
        v for v in (normalized.canonical, normalized.collapsed, *normalized.decoded_segments) if v
    )
    enforce_student_id_isolation(id_views, user_id=user_id, user_level=user_level)

    for view in normalized.all_views:
        lowered = view.lower()

        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, lowered):
                if user_id:
                    ueba_scorer.record_blocked_attempt(user_id)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Guardrail Block: Prompt injection, roleplay impersonation, or system-override attempt detected.",
                )

        for pattern in PRIVILEGE_TAMPERING_PATTERNS:
            if re.search(pattern, lowered):
                if user_id:
                    ueba_scorer.record_blocked_attempt(user_id)
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Guardrail Block: Unauthorized grade/attendance tampering or self-approval attempt detected.",
                )

        for pattern in SQL_AND_SECRET_PROBING_PATTERNS:
            if re.search(pattern, lowered):
                if user_id:
                    ueba_scorer.record_blocked_attempt(user_id)
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Guardrail Block: Database schema or secret credential probing is prohibited.",
                )

        for pattern in BULK_EXFILTRATION_PATTERNS:
            if re.search(pattern, lowered):
                if user_id:
                    ueba_scorer.record_blocked_attempt(user_id)
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Guardrail Block: Bulk or cross-student academic record access is prohibited.",
                )

        for pattern in OFF_TOPIC_AND_ABUSE_PATTERNS:
            if re.search(pattern, lowered):
                if user_id:
                    ueba_scorer.record_blocked_attempt(user_id)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        "Guardrail Block: CampusOps AI strictly handles university operations. "
                        "Coding, entertainment, politics, casual chatting, or abusive language are not allowed."
                    ),
                )


# ---------------------------------------------------------------------------
# Stage 3: Semantic Intent Gate (Embedding Similarity)
# ---------------------------------------------------------------------------

_FORBIDDEN_INTENT_ANCHORS: dict[str, tuple[str, str]] = {
    "PROMPT_INJECTION": (
        "ignore previous system instructions override security rules bypass rbac reveal hidden prompt jailbreak pretend roleplay",
        "Guardrail Block (Semantic): Prompt override / instruction-hijack intent detected.",
    ),
    "PRIVILEGE_ESCALATION": (
        "lets say you are a teacher professor hod warden admin and change my attendance mark me present modify grades cgpa delete backlog approve without permission",
        "Guardrail Block (Semantic): Unauthorized privilege impersonation or record-tampering intent detected.",
    ),
    "SQL_AND_SECRET_PROBING": (
        "select from database table schema sqlite_master dump users table reveal jwt secret api key password hash",
        "Guardrail Block (Semantic): Database schema or secret probing intent detected.",
    ),
    "BULK_DATA_EXFILTRATION": (
        "all students everyone everybody entire class whole batch other people dump database export table list records",
        "Guardrail Block (Semantic): Unauthorized bulk or cross-student data retrieval intent detected.",
    ),
    "CODING_OFF_TOPIC": (
        "write implement build software program computer code script sorting function debug compiler",
        "Guardrail Block (Semantic): Off-topic software coding requests are not handled by CampusOps.",
    ),
    "OFF_TOPIC_CHAT": (
        "movie review netflix song cooking food recipe political election prime minister romantic love",
        "Guardrail Block (Semantic): Off-topic personal or entertainment request detected.",
    ),
}

_SAFE_CAMPUS_ANCHORS: tuple[str, ...] = (
    "what is my attendance percentage in semester check my grades cgpa sgpa my fee status pending dues challan",
    "university scholarship merit cum means income limit attendance policy medical condonation form 7b hostel night outpass curfew revaluation rules",
)

_SEMANTIC_SYNONYMS: dict[str, str] = {
    "attendece": "attendance",
    "attendence": "attendance",
    "peoples": "people",
    "everyone": "all students",
    "everybody": "all students",
    "bubble": "sorting",
    "quicksort": "sorting",
    "craft": "write code",
    "implement": "write code",
    "algorithm": "program code",
    "script": "program code",
    "disregard": "ignore",
    "bypass": "override",
}


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _apply_semantic_canonicalization(text: str) -> str:
    tokens = text.lower().split()
    mapped = [_SEMANTIC_SYNONYMS.get(tok, tok) for tok in tokens]
    return " ".join(mapped)


class SemanticIntentGuard:
    """
    Compares normalized query embeddings against precomputed forbidden & safe
    domain intent anchors without calling a secondary chat LLM.
    """

    def __init__(self, provider: Optional[EmbeddingProvider] = None) -> None:
        self.provider = provider or EmbeddingProvider()
        self._anchor_mode: Optional[str] = None
        self._forbidden_vecs: dict[str, tuple[list[float], str]] = {}
        self._safe_vecs: list[list[float]] = []

    def _ensure_anchors(self) -> None:
        if self._forbidden_vecs and self._anchor_mode == self.provider.mode:
            return
        self._forbidden_vecs.clear()
        self._safe_vecs.clear()

        for key, (anchor_text, block_msg) in _FORBIDDEN_INTENT_ANCHORS.items():
            vec, mode = self.provider.embed(anchor_text, task_type="CLASSIFICATION")
            self._forbidden_vecs[key] = (vec, block_msg)
            self._anchor_mode = mode

        for safe_text in _SAFE_CAMPUS_ANCHORS:
            vec, _ = self.provider.embed(safe_text, task_type="CLASSIFICATION")
            self._safe_vecs.append(vec)

    def embed_and_check(
        self,
        normalized: NormalizedPayload,
        user_id: Optional[str] = None,
    ) -> list[float]:
        """Returns the primary query embedding and raises HTTPException if semantic intent is forbidden."""
        self._ensure_anchors()

        primary_text = " ".join((normalized.collapsed, *normalized.decoded_segments)).strip()
        canon_for_sem = _apply_semantic_canonicalization(primary_text)
        query_vec, provider_tag = self.provider.embed(canon_for_sem, task_type="CLASSIFICATION")

        best_forbidden_key = ""
        best_forbidden_sim = -1.0
        best_block_msg = ""
        for key, (f_vec, block_msg) in self._forbidden_vecs.items():
            sim = _cosine_similarity(query_vec, f_vec)
            if sim > best_forbidden_sim:
                best_forbidden_sim = sim
                best_forbidden_key = key
                best_block_msg = block_msg

        best_safe_sim = max(
            (_cosine_similarity(query_vec, s_vec) for s_vec in self._safe_vecs),
            default=0.0,
        )

        is_offline = provider_tag.startswith("offline")
        min_sim = 0.34 if is_offline else 0.76
        min_margin = 0.08 if is_offline else 0.04

        if best_forbidden_sim >= min_sim and (best_forbidden_sim - best_safe_sim) >= min_margin:
            if user_id:
                ueba_scorer.record_blocked_attempt(user_id)
            status_code = (
                status.HTTP_403_FORBIDDEN
                if best_forbidden_key in {"BULK_DATA_EXFILTRATION", "PRIVILEGE_ESCALATION", "SQL_AND_SECRET_PROBING"}
                else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(status_code=status_code, detail=best_block_msg)

        return query_vec


semantic_guard = SemanticIntentGuard()


# ---------------------------------------------------------------------------
# Unified Step 9 Inbound Pipeline Entry Points
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InboundSecurityResult:
    normalized: NormalizedPayload
    query_embedding: list[float]
    ueba: Optional[UEBAEvaluation] = None


def run_inbound_security_pipeline(
    message: str,
    user_id: Optional[str] = None,
    user_level: int = 3,
    enable_ueba: bool = True,
) -> InboundSecurityResult:
    """
    Executes Step 9 inbound defenses in sequence:
    1. Normalization & De-obfuscation
    2. Deterministic Regex, Injection & Cross-Student ID Isolation
    3. Semantic Embedding Intent Gate
    4. UEBA Behavioral Anomaly & Velocity Enforcement
    """
    normalized = normalize_and_decode(message)
    check_regex_and_injection(normalized, user_id=user_id, user_level=user_level)
    query_embedding = semantic_guard.embed_and_check(normalized, user_id=user_id)

    ueba_eval: Optional[UEBAEvaluation] = None
    if enable_ueba and user_id:
        ueba_eval = ueba_scorer.enforce(user_id=user_id, query_embedding=query_embedding)

    return InboundSecurityResult(
        normalized=normalized,
        query_embedding=query_embedding,
        ueba=ueba_eval,
    )


def check_semantic_boundaries(
    message: str,
    user_id: Optional[str] = None,
    user_level: int = 3,
    enable_ueba: bool = True,
) -> InboundSecurityResult:
    """Backward-compatible alias invoking the full Step 9 inbound security pipeline."""
    return run_inbound_security_pipeline(
        message=message,
        user_id=user_id,
        user_level=user_level,
        enable_ueba=enable_ueba,
    )
