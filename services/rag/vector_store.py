from pathlib import Path
from typing import Any, Optional

try:
    from services.rag.chunking import chunk_text, tokenize_text
    from services.rag.embeddings import EmbeddingProvider
    from services.rag.vector_db import VectorDatabase, COLLECTION_NAME, DEFAULT_DB_PATH
    from services.rag.retriever import HybridRetriever
    from services.rag.context_builder import format_rag_context
except ImportError:
    from campusops.services.rag.chunking import chunk_text, tokenize_text
    from campusops.services.rag.embeddings import EmbeddingProvider
    from campusops.services.rag.vector_db import VectorDatabase, COLLECTION_NAME, DEFAULT_DB_PATH
    from campusops.services.rag.retriever import HybridRetriever
    from campusops.services.rag.context_builder import format_rag_context


class LocalHybridVectorStore:
    """
    Unified Facade orchestrating:
      - Storage Layer: VectorDatabase (SQLite)
      - Embedding Layer: EmbeddingProvider (Gemini / Offline)
      - Processing Layer: chunk_text (Sliding window)
      - Retrieval Layer: HybridRetriever (Dense Cosine + Sparse BM25 + RRF k=60)
    """

    def __init__(self, db_path: Optional[Path] = None, collection_name: str = COLLECTION_NAME) -> None:
        self.db = VectorDatabase(db_path=db_path, collection_name=collection_name)
        self.embedder = EmbeddingProvider()
        self.retriever = HybridRetriever(db=self.db, embedder=self.embedder)
        self.collection_name = collection_name

    def document_exists(self, doc_id: str) -> bool:
        return self.db.document_exists(doc_id)

    def count_chunks(self) -> int:
        return self.db.count_chunks()

    def delete_document(self, doc_id: str) -> int:
        return self.db.delete_document(doc_id)

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        chunk_size: int = 1500,
        overlap: int = 150,
    ) -> int:
        """Chunks documents, computes embeddings, and stores them in the database."""
        stored_count = 0
        for doc in documents:
            doc_id = str(doc["doc_id"])
            title = str(doc["title"])
            category = str(doc.get("category", "GENERAL"))
            required_access_level = int(doc.get("required_access_level", 3))
            raw_text = str(doc["text"])

            chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
            for idx, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}::chunk_{idx}"
                embed_input = f"Title: {title}\nCategory: {category}\nDocument ID: {doc_id}\n{chunk}"
                vector, provider = self.embedder.embed(embed_input, task_type="RETRIEVAL_DOCUMENT")

                self.db.insert_chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    title=title,
                    category=category,
                    required_access_level=required_access_level,
                    chunk_index=idx,
                    text=chunk,
                    vector=vector,
                    provider=provider,
                )
                stored_count += 1
        return stored_count

    def hybrid_search(
        self,
        query: str,
        user_level: int = 3,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Delegates search to HybridRetriever."""
        return self.retriever.search(query=query, user_level=user_level, top_k=top_k)


# Shared singleton instance for application-wide use
vector_store = LocalHybridVectorStore()
