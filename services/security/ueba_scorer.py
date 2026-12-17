"""
UEBA (User & Entity Behavior Analytics) Anomaly Scorer (Step 9 - Layer 3).

Maintains a rolling window of the last N=50 query embedding vectors per user,
computes the centroid mu_u, and evaluates cosine distance + query velocity.
Accounts exhibiting abrupt behavioral drift (d > 0.65) combined with high
query velocity, or repeated blocked probing attempts, are dynamically throttled.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Optional

from fastapi import HTTPException, status


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


@dataclass(frozen=True)
class UEBAEvaluation:
    user_id: str
    allowed: bool
    cosine_distance: float
    velocity_per_min: int
    blocked_attempts_in_window: int
    baseline_count: int
    reason: Optional[str] = None


class UEBAScorer:
    """Rolling centroid anomaly detector and velocity throttler."""

    def __init__(
        self,
        window_size: int = 50,
        velocity_window_sec: float = 60.0,
        distance_threshold: float = 0.65,
        velocity_threshold: int = 10,
        hard_burst_limit: int = 20,
        max_blocked_in_window: int = 3,
        min_baseline_samples: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_size = window_size
        self.velocity_window_sec = velocity_window_sec
        self.distance_threshold = distance_threshold
        self.velocity_threshold = velocity_threshold
        self.hard_burst_limit = hard_burst_limit
        self.max_blocked_in_window = max_blocked_in_window
        self.min_baseline_samples = min_baseline_samples
        self._clock = clock

        self._lock = threading.Lock()
        self._embeddings: dict[str, deque[list[float]]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._blocked_timestamps: dict[str, deque[float]] = defaultdict(deque)

    def reset_user(self, user_id: str) -> None:
        """Clears behavioral state for a user (useful in tests or admin unlock)."""
        key = user_id.strip().upper()
        with self._lock:
            self._embeddings.pop(key, None)
            self._timestamps.pop(key, None)
            self._blocked_timestamps.pop(key, None)

    def _prune_window(self, dq: deque[float], now: float) -> None:
        cutoff = now - self.velocity_window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()

    @staticmethod
    def _compute_centroid(vectors: deque[list[float]]) -> list[float]:
        if not vectors:
            return []
        dim = len(vectors[0])
        summed = [0.0] * dim
        count = 0
        for vec in vectors:
            if len(vec) != dim:
                continue
            for idx, val in enumerate(vec):
                summed[idx] += val
            count += 1
        if count == 0:
            return []
        mean_vec = [val / count for val in summed]
        return _l2_normalize(mean_vec)

    def record_blocked_attempt(self, user_id: str) -> int:
        """Records a blocked guardrail attempt and returns recent blocked count."""
        key = user_id.strip().upper()
        now = self._clock()
        with self._lock:
            blocked_dq = self._blocked_timestamps[key]
            self._prune_window(blocked_dq, now)
            blocked_dq.append(now)
            return len(blocked_dq)

    def evaluate(
        self,
        user_id: str,
        query_embedding: list[float],
        record_on_allow: bool = True,
    ) -> UEBAEvaluation:
        """
        Scores a query embedding against the user's rolling centroid mu_u and velocity.
        Only benign (allowed) queries update the centroid so attackers cannot poison it.
        """
        key = user_id.strip().upper()
        now = self._clock()

        with self._lock:
            ts_dq = self._timestamps[key]
            self._prune_window(ts_dq, now)
            ts_dq.append(now)
            velocity = len(ts_dq)

            blocked_dq = self._blocked_timestamps[key]
            self._prune_window(blocked_dq, now)
            blocked_count = len(blocked_dq)

            emb_dq = self._embeddings[key]
            if emb_dq and query_embedding and len(emb_dq[0]) != len(query_embedding):
                # Embedding dimension changed (e.g. provider switched offline <-> Gemini)
                emb_dq.clear()

            baseline_count = len(emb_dq)
            distance = 0.0
            if baseline_count > 0 and query_embedding:
                centroid = self._compute_centroid(emb_dq)
                distance = round(1.0 - _cosine_similarity(query_embedding, centroid), 4)

            if blocked_count >= self.max_blocked_in_window:
                return UEBAEvaluation(
                    user_id=key,
                    allowed=False,
                    cosine_distance=distance,
                    velocity_per_min=velocity,
                    blocked_attempts_in_window=blocked_count,
                    baseline_count=baseline_count,
                    reason=(
                        f"UEBA Throttle: {blocked_count} blocked security attempts "
                        f"within {int(self.velocity_window_sec)}s."
                    ),
                )

            if velocity > self.hard_burst_limit:
                return UEBAEvaluation(
                    user_id=key,
                    allowed=False,
                    cosine_distance=distance,
                    velocity_per_min=velocity,
                    blocked_attempts_in_window=blocked_count,
                    baseline_count=baseline_count,
                    reason=(
                        f"UEBA Rate Throttle: {velocity} queries in "
                        f"{int(self.velocity_window_sec)}s exceeds burst limit ({self.hard_burst_limit})."
                    ),
                )

            if (
                baseline_count >= self.min_baseline_samples
                and velocity >= self.velocity_threshold
                and distance > self.distance_threshold
            ):
                return UEBAEvaluation(
                    user_id=key,
                    allowed=False,
                    cosine_distance=distance,
                    velocity_per_min=velocity,
                    blocked_attempts_in_window=blocked_count,
                    baseline_count=baseline_count,
                    reason=(
                        f"UEBA Anomaly Throttle: abrupt behavioral drift "
                        f"(distance={distance:.2f} > {self.distance_threshold}, "
                        f"velocity={velocity}/min)."
                    ),
                )

            if record_on_allow and query_embedding:
                emb_dq.append(list(query_embedding))

            return UEBAEvaluation(
                user_id=key,
                allowed=True,
                cosine_distance=distance,
                velocity_per_min=velocity,
                blocked_attempts_in_window=blocked_count,
                baseline_count=baseline_count,
            )

    def enforce(self, user_id: str, query_embedding: list[float]) -> UEBAEvaluation:
        """Evaluates and raises HTTP 429 Too Many Requests when throttled."""
        result = self.evaluate(user_id=user_id, query_embedding=query_embedding)
        if not result.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=result.reason or "UEBA Anomaly Throttle: Request rate/behavior blocked.",
            )
        return result


def _get_shared_ueba_scorer() -> UEBAScorer:
    """Ensures dual import paths (`services.*` and `campusops.services.*`) share one scorer."""
    attr = "_campusops_shared_ueba_scorer"
    existing = getattr(sys, attr, None)
    if existing is None:
        existing = UEBAScorer()
        setattr(sys, attr, existing)
    return existing


ueba_scorer = _get_shared_ueba_scorer()
