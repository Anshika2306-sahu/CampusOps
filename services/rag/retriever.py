import json
import math
from collections import Counter
from typing import Any

try:
    from services.rag.chunking import tokenize_text
    from services.rag.embeddings import EmbeddingProvider
    from services.rag.vector_db import VectorDatabase
except ImportError:
    from campusops.services.rag.chunking import tokenize_text
    from campusops.services.rag.embeddings import EmbeddingProvider
    from campusops.services.rag.vector_db import VectorDatabase

RRF_K = 60


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Computes cosine similarity between two normalized vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_bm25_scores(
    query_tokens: list[str],
    corpus_tokens: list[list[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Computes Okapi BM25 scores for sparse lexical matching."""
    n_docs = len(corpus_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    avg_dl = sum(len(doc) for doc in corpus_tokens) / n_docs
    if avg_dl == 0:
        return [0.0] * n_docs

    doc_freqs: Counter[str] = Counter()
    term_counts: list[Counter[str]] = []
    for doc in corpus_tokens:
        counts = Counter(doc)
        term_counts.append(counts)
        for term in counts:
            doc_freqs[term] += 1

    scores: list[float] = []
    unique_query_terms = set(query_tokens)
    for doc_idx, counts in enumerate(term_counts):
        dl = len(corpus_tokens[doc_idx])
        score = 0.0
        for term in unique_query_terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)

    return scores


class HybridRetriever:
    """
    Search & Ranking Engine for CampusOps.
    Combines Dense Cosine Similarity and Sparse Okapi BM25 via Reciprocal Rank Fusion (RRF, k=60).
    """

    def __init__(self, db: VectorDatabase, embedder: EmbeddingProvider) -> None:
        self.db = db
        self.embedder = embedder

    def search(
        self,
        query: str,
        user_level: int = 3,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """
        Executes RBAC pre-filtered Hybrid Search (Dense + Sparse BM25 + RRF).
        """
        rows = self.db.fetch_chunks_by_access_level(user_level)
        if not rows:
            return []

        query_vec, query_provider = self.embedder.embed(query, task_type="RETRIEVAL_QUERY")
        query_tokens = tokenize_text(query)

        corpus_tokens: list[list[str]] = []
        dense_scores: list[float] = []

        for row in rows:
            searchable_text = f"{row['title']} {row['category']} {row['doc_id']} {row['text']}"
            corpus_tokens.append(tokenize_text(searchable_text))

            stored_vec = json.loads(row["embedding_json"])
            if row["embedding_provider"] == query_provider and len(stored_vec) == len(query_vec):
                dense_scores.append(cosine_similarity(query_vec, stored_vec))
            else:
                fallback_vec = self.embedder._offline_embed(searchable_text)
                fallback_q = self.embedder._offline_embed(query)
                dense_scores.append(cosine_similarity(fallback_q, fallback_vec))

        sparse_scores = compute_bm25_scores(query_tokens, corpus_tokens)

        dense_order = sorted(range(len(rows)), key=lambda i: dense_scores[i], reverse=True)
        sparse_order = sorted(range(len(rows)), key=lambda i: sparse_scores[i], reverse=True)

        dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
        sparse_ranks = {idx: rank + 1 for rank, idx in enumerate(sparse_order)}

        fused_results: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            rrf_score = (1.0 / (RRF_K + dense_ranks[idx])) + (1.0 / (RRF_K + sparse_ranks[idx]))
            if sparse_scores[idx] > 0.0:
                rrf_score += 0.001 * min(sparse_scores[idx], 10.0)

            fused_results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "category": row["category"],
                    "required_access_level": row["required_access_level"],
                    "chunk_index": row["chunk_index"],
                    "text": row["text"],
                    "dense_score": round(dense_scores[idx], 4),
                    "sparse_score": round(sparse_scores[idx], 4),
                    "rrf_score": round(rrf_score, 6),
                }
            )

        fused_results.sort(key=lambda item: item["rrf_score"], reverse=True)
        return fused_results[:top_k]

