"""
CampusOps RAG (Retrieval-Augmented Generation) Subsystem.
Modular Architecture:
  - embeddings: EmbeddingProvider (Gemini + Offline fallback)
  - chunking: tokenize_text, chunk_text
  - vector_db: VectorDatabase (Pure SQLite storage)
  - retriever: HybridRetriever (Dense Cosine + Sparse BM25 + RRF k=60)
  - context_builder: format_rag_context (Prompt augmentation)
  - document_parser: extract_text_from_file (.pdf, .docx, .txt, .md)
  - seed_documents: seed_knowledge_base
  - vector_store: LocalHybridVectorStore, vector_store (Unified Facade)
"""

from services.rag.embeddings import EmbeddingProvider
from services.rag.chunking import chunk_text, tokenize_text
from services.rag.vector_db import VectorDatabase
from services.rag.retriever import HybridRetriever, cosine_similarity, compute_bm25_scores
from services.rag.context_builder import format_rag_context
from services.rag.document_parser import extract_text_from_file
from services.rag.seed_documents import seed_knowledge_base
from services.rag.vector_store import LocalHybridVectorStore, vector_store

__all__ = [
    "EmbeddingProvider",
    "chunk_text",
    "tokenize_text",
    "VectorDatabase",
    "HybridRetriever",
    "cosine_similarity",
    "compute_bm25_scores",
    "format_rag_context",
    "extract_text_from_file",
    "seed_knowledge_base",
    "LocalHybridVectorStore",
    "vector_store",
]
