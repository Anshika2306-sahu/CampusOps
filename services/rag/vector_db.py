import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

COLLECTION_NAME = "campus_knowledge_base"
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "campus_knowledge_base.db"


class VectorDatabase:
    """
    Pure Storage Layer for CampusOps Knowledge Base.
    Manages SQLite table schema, CRUD operations, and index persistence.
    """

    def __init__(self, db_path: Optional[Path] = None, collection_name: str = COLLECTION_NAME) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.collection_name} (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    required_access_level INTEGER NOT NULL DEFAULT 3,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_provider TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS ix_{self.collection_name}_access
                ON {self.collection_name} (required_access_level)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS ix_{self.collection_name}_doc_id
                ON {self.collection_name} (doc_id)
                """
            )
            conn.commit()

    def document_exists(self, doc_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT 1 FROM {self.collection_name} WHERE doc_id = ? LIMIT 1",
                (doc_id,),
            ).fetchone()
            return row is not None

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {self.collection_name}").fetchone()
            return int(row["cnt"]) if row else 0

    def delete_document(self, doc_id: str) -> int:
        """Deletes all chunks belonging to a document ID. Returns number of chunks removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                f"DELETE FROM {self.collection_name} WHERE doc_id = ?",
                (doc_id,),
            )
            conn.commit()
            return cursor.rowcount

    def insert_chunk(
        self,
        chunk_id: str,
        doc_id: str,
        title: str,
        category: str,
        required_access_level: int,
        chunk_index: int,
        text: str,
        vector: list[float],
        provider: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT OR REPLACE INTO {self.collection_name} (
                    chunk_id, doc_id, title, category, required_access_level,
                    chunk_index, text, embedding_json, embedding_provider
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    doc_id,
                    title,
                    category,
                    required_access_level,
                    chunk_index,
                    text,
                    json.dumps(vector),
                    provider,
                ),
            )
            conn.commit()

    def fetch_chunks_by_access_level(self, user_level: int) -> list[sqlite3.Row]:
        """SQL Pre-filtering: Only loads chunks the user has permission to see."""
        with self._connect() as conn:
            return conn.execute(
                f"""
                SELECT chunk_id, doc_id, title, category, required_access_level,
                       chunk_index, text, embedding_json, embedding_provider
                FROM {self.collection_name}
                WHERE required_access_level >= ?
                """,
                (int(user_level),),
            ).fetchall()

