"""SQLite metadata store for documents, sections, chunks, and FAISS mappings.

Architectural boundary: schema and CRUD only. Access control is enforced at query
time by joining `documents.access_scope` in the retrieval layer (Phase 4).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

METADATA_FILENAME = "metadata.db"

_DOCUMENTS_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    document_version_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    access_scope TEXT NOT NULL,
    version TEXT NOT NULL,
    doc_date TEXT,
    status TEXT,
    is_active INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_documents_doc_id ON documents(doc_id);
CREATE INDEX IF NOT EXISTS idx_documents_active_scope ON documents(is_active, access_scope);
"""

_SECTIONS_DDL = """
CREATE TABLE IF NOT EXISTS sections (
    section_id TEXT PRIMARY KEY,
    document_version_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    heading TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    level INTEGER NOT NULL,
    content TEXT NOT NULL,
    version TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    FOREIGN KEY (document_version_id) REFERENCES documents(document_version_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_sections_doc ON sections(document_version_id);
"""

_CHUNKS_DDL = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    section_id TEXT NOT NULL,
    document_version_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    version TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    FOREIGN KEY (section_id) REFERENCES sections(section_id) ON DELETE CASCADE,
    FOREIGN KEY (document_version_id) REFERENCES documents(document_version_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(section_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_version ON chunks(document_version_id);
"""

_FAISS_DDL = """
CREATE TABLE IF NOT EXISTS faiss_mappings (
    vector_id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    section_id TEXT NOT NULL,
    document_version_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
);
"""

_INDEX_META_DDL = """
CREATE TABLE IF NOT EXISTS index_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class MetadataRepository:
    """Read/write access to `data/metadata.db`.

    Args:
        db_path: Path to the SQLite database file.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection with foreign keys enabled.

        Yields:
            An open SQLite connection. Commits on success, rolls back on error.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create all tables if they do not exist."""
        with self.connect() as conn:
            conn.executescript(
                _DOCUMENTS_DDL
                + _SECTIONS_DDL
                + _CHUNKS_DDL
                + _FAISS_DDL
                + _INDEX_META_DDL
            )

    def replace_index_contents(
        self,
        *,
        documents: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        mappings: list[dict[str, Any]],
        metadata: dict[str, str],
    ) -> None:
        """Replace every ingested row and the index metadata in one transaction.

        WHY: a single transaction means readers and crashes see either the old index
        or the new one, never a half-written mix (for example chunks without mappings).

        Args:
            documents: Rows for the `documents` table.
            sections: Rows for the `sections` table.
            chunks: Rows for the `chunks` table.
            mappings: Rows for the `faiss_mappings` table (`vector_id` = FAISS position).
            metadata: Key/value pairs describing the embedding index.
        """
        with self.connect() as conn:
            # Child tables first so foreign keys stay satisfied.
            conn.execute("DELETE FROM faiss_mappings")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM sections")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM index_metadata")
            conn.executemany(
                """
                INSERT INTO documents (
                    document_version_id, doc_id, title, source_filename,
                    access_scope, version, doc_date, status, is_active
                ) VALUES (
                    :document_version_id, :doc_id, :title, :source_filename,
                    :access_scope, :version, :doc_date, :status, :is_active
                )
                """,
                documents,
            )
            conn.executemany(
                """
                INSERT INTO sections (
                    section_id, document_version_id, doc_id, heading, heading_path,
                    level, content, version, source_filename
                ) VALUES (
                    :section_id, :document_version_id, :doc_id, :heading, :heading_path,
                    :level, :content, :version, :source_filename
                )
                """,
                sections,
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, section_id, document_version_id, doc_id, chunk_index,
                    text, version, source_filename
                ) VALUES (
                    :chunk_id, :section_id, :document_version_id, :doc_id, :chunk_index,
                    :text, :version, :source_filename
                )
                """,
                chunks,
            )
            conn.executemany(
                """
                INSERT INTO faiss_mappings (
                    vector_id, chunk_id, section_id, document_version_id, doc_id
                ) VALUES (
                    :vector_id, :chunk_id, :section_id, :document_version_id, :doc_id
                )
                """,
                mappings,
            )
            conn.executemany(
                "INSERT INTO index_metadata (key, value) VALUES (?, ?)",
                list(metadata.items()),
            )

    def get_index_metadata(self) -> dict[str, str]:
        """Return all index metadata entries.

        Returns:
            Mapping of metadata key to value.
        """
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM index_metadata").fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def count_documents(self) -> int:
        """Return the number of document version rows."""
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()
        return int(row["c"]) if row else 0

    def count_active_documents(self) -> int:
        """Return the number of document versions marked active."""
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM documents WHERE is_active = 1").fetchone()
        return int(row["c"]) if row else 0

    def count_sections(self) -> int:
        """Return the number of section rows."""
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM sections").fetchone()
        return int(row["c"]) if row else 0

    def count_chunks(self) -> int:
        """Return the number of chunk rows."""
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()
        return int(row["c"]) if row else 0

    def count_faiss_vectors(self) -> int:
        """Return the number of FAISS mapping rows."""
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM faiss_mappings").fetchone()
        return int(row["c"]) if row else 0

    def get_document(self, document_version_id: str) -> dict[str, Any] | None:
        """Fetch one document version by primary key.

        Args:
            document_version_id: Stable ID for a specific file version.

        Returns:
            Row as a dict, or None if missing.
        """
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_version_id = ?",
                (document_version_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_document_versions_for_doc_id(self, doc_id: str) -> list[dict[str, Any]]:
        """Return all versions stored for a logical `doc_id`.

        Args:
            doc_id: Logical document identifier from frontmatter.

        Returns:
            List of document row dicts.
        """
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ? ORDER BY document_version_id",
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]
