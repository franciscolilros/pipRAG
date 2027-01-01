import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Generator

from piprag.chunking import TextChunk


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    filename: str
    path: str
    status: str
    error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredChunk:
    chunk: TextChunk
    embedding: list[float]


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Repository:
    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self._database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pages (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (document_id, page_number)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    UNIQUE (document_id, chunk_index)
                );
                """
            )

    @staticmethod
    def _document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            filename=row["filename"],
            path=row["path"],
            status=row["status"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_document(self, document_id: str, filename: str, path: Path) -> DocumentRecord:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (id, filename, path, status, created_at, updated_at)
                VALUES (?, ?, ?, 'queued', ?, ?)
                """,
                (document_id, filename, str(path), now, now),
            )
        document = self.get_document(document_id)
        if document is None:
            raise RuntimeError("Created document could not be read back")
        return document

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return self._document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [self._document(row) for row in rows]

    def recover_interrupted(self) -> None:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error = 'Processing was interrupted; retry this document.',
                    updated_at = ?
                WHERE status = 'processing'
                """,
                (now,),
            )

    def claim_next_queued(self) -> DocumentRecord | None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM documents WHERE status = 'queued' "
                "ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE documents SET status = 'processing', error = NULL, updated_at = ? "
                "WHERE id = ? AND status = 'queued'",
                (_now(), row["id"]),
            )
            claimed = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (row["id"],)
            ).fetchone()
        return self._document(claimed)

    def set_status(self, document_id: str, status: str, error: str | None = None) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE documents SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, _now(), document_id),
            )

    def save_extracted_content(
        self,
        document_id: str,
        pages: list[tuple[int, str]],
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        with self._connection() as connection:
            connection.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.executemany(
                "INSERT INTO pages (document_id, page_number, text) VALUES (?, ?, ?)",
                [(document_id, page_number, text) for page_number, text in pages],
            )
            connection.executemany(
                """
                INSERT INTO chunks
                    (document_id, chunk_index, page_number, text, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.text,
                        json.dumps(embedding, allow_nan=False),
                    )
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ],
            )
            connection.execute(
                "UPDATE documents SET status = 'ready', error = NULL, updated_at = ? "
                "WHERE id = ?",
                (_now(), document_id),
            )

    def save_unqueryable(self, document_id: str) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.execute(
                "UPDATE documents SET status = 'unqueryable', error = NULL, updated_at = ? "
                "WHERE id = ?",
                (_now(), document_id),
            )

    def get_pages(self, document_id: str) -> list[tuple[int, str]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT page_number, text FROM pages WHERE document_id = ? "
                "ORDER BY page_number",
                (document_id,),
            ).fetchall()
        return [(row["page_number"], row["text"]) for row in rows]

    def get_chunks(self, document_id: str) -> list[StoredChunk]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT chunk_index, page_number, text, embedding FROM chunks "
                "WHERE document_id = ? ORDER BY chunk_index",
                (document_id,),
            ).fetchall()
        return [
            StoredChunk(
                chunk=TextChunk(
                    text=row["text"],
                    page_number=row["page_number"],
                    chunk_index=row["chunk_index"],
                ),
                embedding=json.loads(row["embedding"]),
            )
            for row in rows
        ]

    def retry(self, document_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE documents SET status = 'queued', error = NULL, updated_at = ? "
                "WHERE id = ? AND status IN ('failed', 'unqueryable')",
                (_now(), document_id),
            )
        return cursor.rowcount == 1
