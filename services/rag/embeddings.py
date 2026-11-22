import hashlib
import logging
import math
import os
from typing import Any

from dotenv import load_dotenv

try:
    from services.rag.chunking import tokenize_text
except ImportError:
    from campusops.services.rag.chunking import tokenize_text

load_dotenv()
logger = logging.getLogger(__name__)

FALLBACK_EMBEDDING_DIM = 384


class EmbeddingProvider:
    """
    Generates dense embeddings via Google Gemini (text-embedding-004).
    Supports both `google-genai` and legacy `google-generativeai` SDKs,
    with a deterministic offline feature-hashing fallback.
    """

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.mode = "offline"
        self._client: Any = None
        self._legacy_genai: Any = None

        if self.api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self.api_key)
                self.mode = "google-genai"
                logger.info("RAG Embeddings initialized with google-genai (text-embedding-004).")
            except ImportError:
                try:
                    import google.generativeai as legacy_genai  # type: ignore

                    legacy_genai.configure(api_key=self.api_key)
                    self._legacy_genai = legacy_genai
                    self.mode = "google-generativeai"
                    logger.info("RAG Embeddings initialized with google-generativeai (text-embedding-004).")
                except ImportError:
                    logger.warning(
                        "Neither google-genai nor google-generativeai is installed; "
                        "using offline deterministic embeddings."
                    )
        else:
            logger.warning("GEMINI_API_KEY not found in environment; using offline deterministic embeddings.")

    def embed(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> tuple[list[float], str]:
        """Returns (vector, provider_tag) so vector spaces stay consistent."""
        if self.mode == "google-genai" and self._client is not None:
            try:
                response = self._client.models.embed_content(
                    model="text-embedding-004",
                    contents=text,
                )
                vector = list(response.embeddings[0].values)
                return self._l2_normalize(vector), "gemini-text-embedding-004"
            except Exception as exc:
                logger.warning("Gemini embed_content failed (%s); falling back to offline embedder.", exc)
                self.mode = "offline"

        if self.mode == "google-generativeai" and self._legacy_genai is not None:
            try:
                response = self._legacy_genai.embed_content(
                    model="models/text-embedding-004",
                    content=text,
                    task_type=task_type.lower(),
                )
                vector = list(response["embedding"])
                return self._l2_normalize(vector), "gemini-text-embedding-004"
            except Exception as exc:
                logger.warning("Legacy Gemini embed_content failed (%s); falling back to offline embedder.", exc)
                self.mode = "offline"

        return self._offline_embed(text), "offline-hash-384"

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]

    def _offline_embed(self, text: str) -> list[float]:
        """
        Deterministic feature-hashing embedding combining word tokens and character 3-grams.
        Zero external dependencies; guarantees reproducible cosine similarity offline.
        """
        vec = [0.0] * FALLBACK_EMBEDDING_DIM
        tokens = tokenize_text(text)

        features: list[str] = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append(f"ng:{token[i:i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % FALLBACK_EMBEDDING_DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        return self._l2_normalize(vec)

