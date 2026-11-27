"""Shared, ACL-enforced retrieval: source listing, hybrid search, and section lookup.

Architectural boundary: the only module that combines FAISS, SQLite, and access scopes for
reads. LangGraph (Phase 5) and MCP (Phase 6) call these functions and never query storage
directly. Every function takes the caller's `AuthContext`, and the allowed scopes come from
`get_allowed_doc_scopes(auth.team)`, so access is decided by server code, not by the prompt.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings

from app.core.auth import AuthContext
from app.core.config import get_allowed_doc_scopes
from app.llm.base import ModelProviderAdapter
from app.services.reranker import RerankCandidate, rerank
from app.storage.db import METADATA_FILENAME, MetadataRepository
from app.storage.vector_store import FAISS_INDEX_FILENAME, FaissVectorStore

MAX_TOP_K = 20
MAX_QUERY_CHARS = 1000
# WHY: the candidate pool starts at 4x top_k, so a few restricted chunks cannot crowd out
# every authorized one. It doubles until enough authorized sections are found.
POOL_MULTIPLIER = 4
# WHY: SQLite caps bound parameters per statement. IN lists are sent in batches of this size.
_SQL_BATCH = 500


@dataclass(frozen=True)
class KnowledgeIndex:
    """Read-only handles to the ingested index, loaded once at startup.

    WHY: immutable and shared across requests. Each query opens its own SQLite connection,
    and nothing caches team or request state here.

    Attributes:
        repo: SQLite metadata repository.
        store: FAISS vector store holding the active chunks.
        embeddings: LangChain embeddings used to embed queries.
    """

    repo: MetadataRepository
    store: FaissVectorStore
    embeddings: Embeddings

    @classmethod
    def load(cls, data_dir: Path, adapter: ModelProviderAdapter) -> KnowledgeIndex:
        """Open the index in `data_dir` and check it matches the configured embedding model.

        WHY: vectors from one embedding model cannot be compared with queries from another,
        so a mismatch is refused at startup rather than returning meaningless results.

        Args:
            data_dir: Directory holding `metadata.db` and `chunks.index`.
            adapter: Configured model adapter supplying the query embeddings.

        Returns:
            A ready-to-use `KnowledgeIndex`.

        Raises:
            FileNotFoundError: If the index files are missing. Run `python -m scripts.ingest`.
            ValueError: If the index was built with another embedding model or is out of step.
        """
        db_path = data_dir / METADATA_FILENAME
        if not db_path.is_file() or not (data_dir / FAISS_INDEX_FILENAME).is_file():
            raise FileNotFoundError(f"Index not found in {data_dir}. Run `python -m scripts.ingest`.")

        repo = MetadataRepository(db_path)
        meta = repo.get_index_metadata()
        if meta.get("embedding_provider") != adapter.provider_name or meta.get("embedding_model") != adapter.embedding_model_name:
            raise ValueError(
                "Index was built with a different embedding model "
                f"({meta.get('embedding_provider')}/{meta.get('embedding_model')}). "
                "Rerun `python -m scripts.ingest`."
            )

        store = FaissVectorStore.load(data_dir, int(meta.get("embedding_dim", "0")))
        expected = int(meta.get("vector_count", "-1"))
        if store.ntotal != expected or repo.count_faiss_vectors() != expected:
            raise ValueError("Index files are out of step (FAISS and SQLite counts differ). Rerun `python -m scripts.ingest`.")

        return cls(repo=repo, store=store, embeddings=adapter.get_embeddings())


def _placeholders(count: int) -> str:
    """Return ``count`` SQL bind placeholders separated by commas."""
    return ", ".join("?" for _ in range(count))


def _batched(values: Sequence[Any]) -> Iterable[Sequence[Any]]:
    """Yield `values` in slices that respect SQLite's bound-parameter limit."""
    for start in range(0, len(values), _SQL_BATCH):
        yield values[start : start + _SQL_BATCH]


def list_accessible_sources(index: KnowledgeIndex, auth: AuthContext) -> list[dict[str, Any]]:
    """List the active document versions the caller's team may read.

    Args:
        index: Loaded knowledge index.
        auth: Caller identity from Bearer auth.

    Returns:
        One dict per visible document with `doc_id`, `title`, `source_filename`, `version`, and `date`.

    Raises:
        ValueError: If `auth.team` is unknown (fails closed).
    """
    scopes = get_allowed_doc_scopes(auth.team)
    sql = (
        "SELECT doc_id, title, source_filename, version, doc_date FROM documents "
        f"WHERE is_active = 1 AND access_scope IN ({_placeholders(len(scopes))}) "
        "ORDER BY title, version"
    )
    with index.repo.connect() as conn:
        rows = conn.execute(sql, scopes).fetchall()
    return [
        {
            "doc_id": row["doc_id"],
            "title": row["title"],
            "source_filename": row["source_filename"],
            "version": row["version"],
            "date": row["doc_date"],
        }
        for row in rows
    ]


def _authorized_vector_hits(
    index: KnowledgeIndex, vector_ids: Sequence[int], scopes: Sequence[str]
) -> dict[int, tuple[str, str]]:
    """Return the vector IDs that are active and in scope, mapped to (chunk_id, section_id).

    WHY: the authorization join runs in SQLite before any chunk text is loaded. A restricted
    chunk never reaches Python memory on the way to the reranker.
    """
    allowed: dict[int, tuple[str, str]] = {}
    for batch in _batched(list(vector_ids)):
        sql = (
            "SELECT fm.vector_id, fm.chunk_id, fm.section_id FROM faiss_mappings fm "
            "JOIN documents d ON d.document_version_id = fm.document_version_id "
            f"WHERE fm.vector_id IN ({_placeholders(len(batch))}) "
            f"AND d.is_active = 1 AND d.access_scope IN ({_placeholders(len(scopes))})"
        )
        with index.repo.connect() as conn:
            rows = conn.execute(sql, [*batch, *scopes]).fetchall()
        for row in rows:
            allowed[int(row["vector_id"])] = (str(row["chunk_id"]), str(row["section_id"]))
    return allowed


def _load_candidates(
    index: KnowledgeIndex, chunk_ids: Sequence[str], scopes: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Load display fields for authorized chunks. Scope is re-checked here (defence in depth)."""
    rows_by_chunk: dict[str, dict[str, Any]] = {}
    for batch in _batched(list(chunk_ids)):
        sql = (
            "SELECT c.chunk_id, c.text, s.heading_path, d.doc_id, d.title, d.source_filename, d.version "
            "FROM chunks c "
            "JOIN sections s ON s.section_id = c.section_id "
            "JOIN documents d ON d.document_version_id = c.document_version_id "
            f"WHERE c.chunk_id IN ({_placeholders(len(batch))}) "
            f"AND d.is_active = 1 AND d.access_scope IN ({_placeholders(len(scopes))})"
        )
        with index.repo.connect() as conn:
            rows = conn.execute(sql, [*batch, *scopes]).fetchall()
        for row in rows:
            rows_by_chunk[str(row["chunk_id"])] = dict(row)
    return rows_by_chunk


def search_authorized_knowledge(
    index: KnowledgeIndex, auth: AuthContext, query: str, top_k: int = 5
) -> list[dict[str, Any]]:
    """Return the best authorized sections for a query, one result per section.

    Pipeline:
      1. Embed the query and take the top `4 * top_k` FAISS candidates.
      2. Keep only active, in-scope chunks (SQLite join, before text is loaded).
      3. If fewer than `top_k` distinct sections remain and the index has more vectors,
         double the pool and repeat.
      4. Rerank the authorized candidates (vector, keyword, and heading evidence).
      5. Keep the best chunk per section and return the first `top_k`.

    Args:
        index: Loaded knowledge index.
        auth: Caller identity. Its team alone decides which documents may appear.
        query: Free-text question. Never trusted for identity.
        top_k: Maximum number of sections to return (1 to `MAX_TOP_K`).

    Returns:
        Result dicts with `doc_id`, `title`, `source_filename`, `version`, `section_id`,
        `section_heading`, `score` (hybrid, rounded), and `snippet` (the chunk text).

    Raises:
        ValueError: If `top_k` is out of range, the query is too long, or `auth.team` is unknown.
    """
    cleaned = query.strip()
    if not cleaned:
        return []
    if len(cleaned) > MAX_QUERY_CHARS:
        raise ValueError(f"query exceeds {MAX_QUERY_CHARS} characters")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")

    scopes = get_allowed_doc_scopes(auth.team)
    total = index.store.ntotal
    if total == 0:
        return []

    query_vector = np.asarray(index.embeddings.embed_query(cleaned), dtype=np.float32)
    pool = top_k * POOL_MULTIPLIER
    while True:
        k = min(pool, total)
        scores, positions = index.store.search(query_vector, k)
        hits: dict[int, float] = {}
        for position, score in zip(positions[0].tolist(), scores[0].tolist()):
            if position >= 0:
                hits[int(position)] = float(score)
        allowed = _authorized_vector_hits(index, list(hits), scopes)
        distinct_sections = {section_id for _, section_id in allowed.values()}
        if len(distinct_sections) >= top_k or k >= total:
            break
        pool *= 2

    if not allowed:
        return []

    chunk_ids = [chunk_id for chunk_id, _ in allowed.values()]
    rows = _load_candidates(index, chunk_ids, scopes)
    candidates: list[RerankCandidate] = []
    chunk_section: dict[str, str] = {}
    for vector_id, (chunk_id, section_id) in allowed.items():
        row = rows.get(chunk_id)
        if row is None:
            continue
        chunk_section[chunk_id] = section_id
        candidates.append(
            RerankCandidate(
                key=chunk_id,
                cosine=hits[vector_id],
                text=str(row["text"]),
                heading=str(row["heading_path"]),
            )
        )

    results: list[dict[str, Any]] = []
    seen_sections: set[str] = set()
    for scored in rerank(cleaned, candidates):
        section_id = chunk_section[scored.candidate.key]
        if section_id in seen_sections:
            continue
        seen_sections.add(section_id)
        row = rows[scored.candidate.key]
        results.append(
            {
                "doc_id": row["doc_id"],
                "title": row["title"],
                "source_filename": row["source_filename"],
                "version": row["version"],
                "section_id": section_id,
                "section_heading": row["heading_path"],
                "score": round(scored.score, 4),
                "snippet": row["text"],
            }
        )
        if len(results) == top_k:
            break
    return results


def get_authorized_section(index: KnowledgeIndex, auth: AuthContext, section_id: str) -> dict[str, Any] | None:
    """Return one section's full content if the caller may read it.

    WHY: a missing section and a restricted one both return None. The caller then sends one
    generic reply, so a response never reveals that a restricted section exists.

    Args:
        index: Loaded knowledge index.
        auth: Caller identity from Bearer auth.
        section_id: Stable section ID (for example from `search_authorized_knowledge`).

    Returns:
        A dict with `section_id`, `doc_id`, `title`, `source_filename`, `version`,
        `section_heading`, and `content`. None if missing, inactive, or out of scope.

    Raises:
        ValueError: If `auth.team` is unknown (fails closed).
    """
    scopes = get_allowed_doc_scopes(auth.team)
    sql = (
        "SELECT s.section_id, s.heading_path, s.content, s.version, s.source_filename, d.doc_id, d.title "
        "FROM sections s "
        "JOIN documents d ON d.document_version_id = s.document_version_id "
        f"WHERE s.section_id = ? AND d.is_active = 1 AND d.access_scope IN ({_placeholders(len(scopes))})"
    )
    with index.repo.connect() as conn:
        row = conn.execute(sql, [section_id.strip(), *scopes]).fetchone()
    if row is None:
        return None
    return {
        "section_id": row["section_id"],
        "doc_id": row["doc_id"],
        "title": row["title"],
        "source_filename": row["source_filename"],
        "version": row["version"],
        "section_heading": row["heading_path"],
        "content": row["content"],
    }
