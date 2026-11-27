"""Markdown knowledge-base ingestion: ACL, versioning, sectioning, chunking, embedding.

Architectural boundary: writes SQLite + FAISS only. Permissions come from filenames,
never from frontmatter. Frontmatter that disagrees with the filename is rejected, so a
confidential file can never be broadened by a metadata typo. Never reads or indexes
`test_questions_all.md`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from langchain_core.embeddings import Embeddings
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.constants import SCOPE_ALL, TEAM_FINANCE, TEAM_HR
from app.core.text import (
    parse_version_tuple,
    slugify,
    version_from_filename,
    version_to_suffix,
)
from app.llm.base import ModelProviderAdapter
from app.storage.db import METADATA_FILENAME, MetadataRepository
from app.storage.vector_store import FaissVectorStore

logger = logging.getLogger("secure_kb.ingestion")

_EXCLUDED_BASENAMES = frozenset({"test_questions_all.md"})
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
# WHY: small batches + retries reduce 429s on Gemini free-tier embedding quotas.
_EMBED_BATCH_SIZE = 16
_DEFAULT_CHUNK_SIZE = 1200
_DEFAULT_CHUNK_OVERLAP = 150
_CONFIDENTIALITY_SCOPES = {"hr only": TEAM_HR, "finance only": TEAM_FINANCE}

ChunkGranularity = str  # "subsection" | "chapter"


class _FrontmatterLoader(yaml.SafeLoader):
    """SafeLoader that keeps dotted numbers such as ``1.10`` as strings.

    WHY: YAML reads ``1.10`` as the float ``1.1``, which silently changes the version.
    """


_FrontmatterLoader.yaml_implicit_resolvers = {
    first_char: [(tag, regex) for tag, regex in resolvers if tag != "tag:yaml.org,2002:float"]
    for first_char, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


@dataclass
class ParsedDocument:
    """One Markdown file after frontmatter and filename ACL resolution."""

    source_filename: str
    source_path: Path
    doc_id: str
    title: str
    version: str
    doc_date: str | None
    status: str | None
    access_scope: str
    document_version_id: str
    body: str
    is_active: bool = False
    frontmatter_team: str | None = None


@dataclass
class SectionRecord:
    """A logical section ready for SQLite."""

    section_id: str
    heading: str
    heading_path: str
    level: int
    content: str


@dataclass
class IngestionStats:
    """Summary counters from a full ingest run."""

    files_seen: int = 0
    files_ingested: int = 0
    documents: int = 0
    active_documents: int = 0
    sections: int = 0
    chunks: int = 0
    vectors: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class _RawHeading:
    level: int
    title: str
    line_index: int


def access_scope_from_filename(filename: str) -> str:
    """Derive document ACL from the filename prefix.

    WHY: filename is the single source of truth for access scope (per assignment plan).

    Args:
        filename: Basename of the Markdown file.

    Returns:
        ``hr``, ``finance``, or ``all``.
    """
    lowered = filename.lower()
    if lowered.startswith("hr_"):
        return TEAM_HR
    if lowered.startswith("finance_"):
        return TEAM_FINANCE
    if lowered.startswith("all_"):
        return SCOPE_ALL
    return SCOPE_ALL


def _normalize_frontmatter_team(team: str | None) -> str | None:
    if team is None:
        return None
    value = str(team).strip().lower()
    if value == "general":
        return SCOPE_ALL
    return value or None


def _declared_scopes(frontmatter_team: str | None, confidentiality: str | None) -> set[str]:
    """Collect every scope the frontmatter declares, from `team` and `confidentiality`.

    Args:
        frontmatter_team: Raw `team` value, if present.
        confidentiality: Raw `confidentiality` value, if present.

    Returns:
        Set of scope identifiers the frontmatter asserts.
    """
    scopes: set[str] = set()
    normalized_team = _normalize_frontmatter_team(frontmatter_team)
    if normalized_team:
        scopes.add(normalized_team)
    if confidentiality:
        mapped = _CONFIDENTIALITY_SCOPES.get(confidentiality.strip().lower())
        if mapped:
            scopes.add(mapped)
    return scopes


def _validate_scope_consistency(filename: str, filename_scope: str, declared: set[str]) -> None:
    """Reject files whose frontmatter disagrees with their filename.

    WHY: the old behaviour only logged a warning and used the filename scope. That let a
    file marked `team: hr` but named without a prefix become visible to everyone. Ingestion
    now stops instead of guessing.

    Args:
        filename: Basename of the file, for the error message.
        filename_scope: Scope derived from the filename.
        declared: Scopes asserted by the frontmatter.

    Raises:
        ValueError: If any declared scope differs from the filename scope.
    """
    conflicting = sorted(scope for scope in declared if scope != filename_scope)
    if conflicting:
        raise ValueError(
            f"{filename}: frontmatter declares {conflicting} but the filename gives scope "
            f"'{filename_scope}'. Fix the filename or the frontmatter; ingestion refuses to guess."
        )


def split_frontmatter(raw_text: str) -> tuple[dict[str, object], str]:
    """Split optional YAML frontmatter from Markdown body.

    Args:
        raw_text: Full file contents.

    Returns:
        Tuple of parsed metadata dict and body text.
    """
    text = raw_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = yaml.load(parts[1], Loader=_FrontmatterLoader) or {}
    body = parts[2].lstrip("\n")
    return dict(meta), body


def _resolve_version(meta: dict[str, object], filename: str) -> str:
    version = str(meta.get("version") or "").strip()
    if version:
        return version
    from_name = version_from_filename(filename)
    if from_name:
        return from_name.replace("v", "", 1) if from_name.startswith("v") else from_name
    return "1.0"


def parse_document_file(path: Path, warnings: list[str]) -> ParsedDocument | None:
    """Parse one ``docs/*.md`` file into a `ParsedDocument`.

    Args:
        path: Path to the Markdown file.
        warnings: Collector for non-fatal validation messages (for example a missing `doc_id`).

    Returns:
        Parsed document, or None if the file is excluded.

    Raises:
        ValueError: If the frontmatter declares a scope that conflicts with the filename.
    """
    if path.name in _EXCLUDED_BASENAMES:
        return None
    if path.suffix.lower() != ".md":
        return None

    raw = path.read_text(encoding="utf-8")
    meta, body = split_frontmatter(raw)

    doc_id = str(meta.get("doc_id") or "").strip()
    if not doc_id:
        stem = path.stem.replace("_", "-")
        doc_id = stem
        warnings.append(f"{path.name}: missing doc_id in frontmatter; using '{doc_id}'")

    title = str(meta.get("title") or doc_id).strip()
    version = _resolve_version(meta, path.name)
    doc_date = str(meta.get("date")).strip() if meta.get("date") is not None else None
    status = str(meta.get("status")).strip() if meta.get("status") is not None else None
    frontmatter_team = str(meta.get("team")).strip() if meta.get("team") is not None else None
    confidentiality = str(meta.get("confidentiality")) if meta.get("confidentiality") is not None else None

    access_scope = access_scope_from_filename(path.name)
    _validate_scope_consistency(path.name, access_scope, _declared_scopes(frontmatter_team, confidentiality))

    document_version_id = f"{doc_id}-{version_to_suffix(version)}"
    if not str(meta.get("version") or "").strip():
        if from_fn := version_from_filename(path.name):
            document_version_id = f"{doc_id}-{from_fn}"

    return ParsedDocument(
        source_filename=path.name,
        source_path=path,
        doc_id=doc_id,
        title=title,
        version=version,
        doc_date=doc_date,
        status=status,
        access_scope=access_scope,
        document_version_id=document_version_id,
        body=body,
        frontmatter_team=frontmatter_team,
    )


def _is_superseded(status: str | None) -> bool:
    return "superseded" in (status or "").lower()


def assign_active_versions(documents: list[ParsedDocument]) -> None:
    """Mark exactly one active version per `doc_id` (never superseded rows).

    Args:
        documents: Parsed docs for the run; `is_active` is set in place.
    """
    by_doc_id: dict[str, list[ParsedDocument]] = {}
    for doc in documents:
        by_doc_id.setdefault(doc.doc_id, []).append(doc)

    for group in by_doc_id.values():
        for doc in group:
            if _is_superseded(doc.status):
                doc.is_active = False

        non_superseded = [d for d in group if not _is_superseded(d.status)]
        pool = non_superseded or group
        winner = max(pool, key=lambda d: parse_version_tuple(d.version))

        for doc in group:
            if _is_superseded(doc.status):
                doc.is_active = False
            else:
                doc.is_active = doc is winner


def _ensure_unique_version_ids(documents: list[ParsedDocument]) -> None:
    """Fail fast if two files would share a `document_version_id` primary key.

    Args:
        documents: Parsed docs for the run.

    Raises:
        ValueError: If two files produce the same `document_version_id`.
    """
    seen: dict[str, str] = {}
    for doc in documents:
        if doc.document_version_id in seen:
            raise ValueError(
                f"{doc.source_filename} and {seen[doc.document_version_id]} both map to "
                f"document_version_id '{doc.document_version_id}'"
            )
        seen[doc.document_version_id] = doc.source_filename


def _find_headings(lines: list[str]) -> list[_RawHeading]:
    headings: list[_RawHeading] = []
    for idx, line in enumerate(lines):
        match = _HEADING_RE.match(line.strip())
        if match:
            headings.append(_RawHeading(level=len(match.group(1)), title=match.group(2).strip(), line_index=idx))
    return headings


def _heading_path_at(headings: list[_RawHeading], start_index: int) -> tuple[str, int]:
    stack: list[_RawHeading] = []
    for h in headings[: start_index + 1]:
        while stack and stack[-1].level >= h.level:
            stack.pop()
        stack.append(h)
    path = " > ".join(item.title for item in stack)
    level = headings[start_index].level
    return path, level


def _section_start_indices(headings: list[_RawHeading], granularity: ChunkGranularity) -> list[int]:
    if not headings:
        return []

    indices: list[int] = []
    for i, heading in enumerate(headings):
        if granularity == "chapter":
            if heading.level == 2:
                indices.append(i)
            continue

        if heading.level >= 3:
            indices.append(i)
            continue

        if heading.level == 2:
            has_child_h3 = False
            for j in range(i + 1, len(headings)):
                if headings[j].level <= 2:
                    break
                if headings[j].level >= 3:
                    has_child_h3 = True
                    break
            if not has_child_h3:
                indices.append(i)

    return indices


def parse_sections(body: str, document_version_id: str, granularity: ChunkGranularity) -> list[SectionRecord]:
    """Split document body into sections based on heading granularity.

    Args:
        body: Markdown body without frontmatter.
        document_version_id: Version-specific document primary key.
        granularity: ``subsection`` (default) or ``chapter`` (Part G experiment).

    Returns:
        Ordered section records with deterministic IDs.
    """
    lines = body.splitlines()
    headings = _find_headings(lines)
    if not headings:
        content = body.strip()
        if not content:
            return []
        section_id = f"{document_version_id}::{slugify('document')}"
        return [
            SectionRecord(
                section_id=section_id,
                heading="Document",
                heading_path="Document",
                level=1,
                content=content,
            )
        ]

    start_indices = _section_start_indices(headings, granularity)
    if not start_indices:
        return []

    sections: list[SectionRecord] = []
    for pos, start_idx in enumerate(start_indices):
        heading = headings[start_idx]
        heading_path, level = _heading_path_at(headings, start_idx)
        next_line = headings[start_indices[pos + 1]].line_index if pos + 1 < len(start_indices) else len(lines)
        content_lines = lines[heading.line_index + 1 : next_line]
        content = "\n".join(content_lines).strip()
        if not content:
            continue

        section_id = f"{document_version_id}::{slugify(heading_path)}"
        sections.append(
            SectionRecord(
                section_id=section_id,
                heading=heading.title,
                heading_path=heading_path,
                level=level,
                content=content,
            )
        )
    return sections


def split_section_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split long section text into overlapping chunks.

    Args:
        text: Section body text.
        chunk_size: Maximum characters per chunk.
        overlap: Character overlap between consecutive chunks.

    Returns:
        One or more chunk strings (empty input yields no chunks).
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def contextualize_for_embedding(document_title: str, heading_path: str, chunk_text: str) -> str:
    """Prefix a chunk with its document title and heading path before embedding.

    WHY: a chunk body often omits the topic words (for example "Band C" never says
    "salary"). The title and heading supply them, which improves retrieval. The stored
    chunk text stays unprefixed for display and citations.

    Args:
        document_title: Title from frontmatter.
        heading_path: Full heading path of the section, e.g. ``Leave Policy > Annual Leave``.
        chunk_text: Raw chunk body.

    Returns:
        The text sent to the embedding model.
    """
    return f"{document_title} > {heading_path}\n\n{chunk_text}"


def discover_markdown_files(docs_dir: Path) -> list[Path]:
    """List ingestible Markdown files under `docs_dir`.

    Args:
        docs_dir: Knowledge-base root.

    Returns:
        Sorted list of ``*.md`` paths, excluding the test answer key filename.
    """
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"DOCS_DIR does not exist: {docs_dir}")
    files = sorted(p for p in docs_dir.glob("*.md") if p.name not in _EXCLUDED_BASENAMES)
    return files


def _is_transient_embed_error(exc: BaseException) -> bool:
    message = str(exc)
    return "429" in message or "RESOURCE_EXHAUSTED" in message or "503" in message


@retry(
    retry=retry_if_exception(_is_transient_embed_error),
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=1.5, min=4, max=90),
    reraise=True,
)
def _embed_batch_with_retry(embeddings: Embeddings, batch: list[str]) -> list[list[float]]:
    """Embed one batch, retrying on provider rate limits."""
    return embeddings.embed_documents(batch)


def _embed_in_batches(adapter: ModelProviderAdapter, texts: list[str]) -> np.ndarray:
    """Embed many chunk texts via the LangChain embeddings adapter.

    Args:
        adapter: Model provider supplying ``Embeddings``.
        texts: Contextualized chunk texts in FAISS row order.

    Returns:
        ``float32`` matrix of shape ``(len(texts), dim)``.
    """
    embeddings = adapter.get_embeddings()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _EMBED_BATCH_SIZE):
        batch = texts[start : start + _EMBED_BATCH_SIZE]
        vectors.extend(_embed_batch_with_retry(embeddings, batch))
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    return np.asarray(vectors, dtype=np.float32)


def run_ingestion(
    *,
    docs_dir: Path,
    data_dir: Path,
    adapter: ModelProviderAdapter,
    granularity: ChunkGranularity = "subsection",
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> IngestionStats:
    """Parse `docs/`, embed active chunks, then atomically replace SQLite and FAISS.

    Ordering guarantees:
      1. Every validation (ACL conflicts, duplicate version IDs) runs before any write.
      2. Embedding runs before any write, so a provider failure leaves the previous index intact.
      3. SQLite is replaced in a single transaction; FAISS is written via temp file + rename.

    Args:
        docs_dir: Directory containing Markdown sources.
        data_dir: Directory for ``metadata.db`` and FAISS index files.
        adapter: LLM adapter used only for embeddings in this phase.
        granularity: Section split mode (``subsection`` or ``chapter``).
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Counts and warnings from the ingest pass.

    Raises:
        ValueError: On an ACL conflict or a duplicate document version. Nothing is written.
    """
    stats = IngestionStats()
    paths = discover_markdown_files(docs_dir)
    stats.files_seen = len(paths)

    parsed: list[ParsedDocument] = []
    for path in paths:
        doc = parse_document_file(path, stats.warnings)
        if doc is not None:
            parsed.append(doc)

    assign_active_versions(parsed)
    _ensure_unique_version_ids(parsed)
    stats.files_ingested = len(parsed)
    stats.documents = len(parsed)
    stats.active_documents = sum(1 for d in parsed if d.is_active)

    document_rows: list[dict[str, object]] = []
    section_rows: list[dict[str, object]] = []
    chunk_rows: list[dict[str, object]] = []
    active_chunk_rows: list[dict[str, object]] = []
    embed_texts: list[str] = []

    for doc in parsed:
        document_rows.append(
            {
                "document_version_id": doc.document_version_id,
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_filename": doc.source_filename,
                "access_scope": doc.access_scope,
                "version": doc.version,
                "doc_date": doc.doc_date,
                "status": doc.status,
                "is_active": 1 if doc.is_active else 0,
            }
        )

        sections = parse_sections(doc.body, doc.document_version_id, granularity)
        stats.sections += len(sections)

        for section in sections:
            section_rows.append(
                {
                    "section_id": section.section_id,
                    "document_version_id": doc.document_version_id,
                    "doc_id": doc.doc_id,
                    "heading": section.heading,
                    "heading_path": section.heading_path,
                    "level": section.level,
                    "content": section.content,
                    "version": doc.version,
                    "source_filename": doc.source_filename,
                }
            )

            chunks = split_section_chunks(section.content, chunk_size, chunk_overlap)
            for chunk_index, chunk_text in enumerate(chunks):
                row = {
                    "chunk_id": f"{section.section_id}::chunk-{chunk_index}",
                    "section_id": section.section_id,
                    "document_version_id": doc.document_version_id,
                    "doc_id": doc.doc_id,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "version": doc.version,
                    "source_filename": doc.source_filename,
                }
                chunk_rows.append(row)
                if doc.is_active:
                    active_chunk_rows.append(row)
                    embed_texts.append(contextualize_for_embedding(doc.title, section.heading_path, chunk_text))

    stats.chunks = len(chunk_rows)

    if embed_texts:
        matrix = _embed_in_batches(adapter, embed_texts)
        dimension = int(matrix.shape[1])
    else:
        matrix = np.zeros((0, 0), dtype=np.float32)
        dimension = len(adapter.get_embeddings().embed_query("probe"))

    store = FaissVectorStore(dimension)
    store.build(matrix)

    mapping_rows: list[dict[str, object]] = [
        {
            "vector_id": vector_id,
            "chunk_id": row["chunk_id"],
            "section_id": row["section_id"],
            "document_version_id": row["document_version_id"],
            "doc_id": row["doc_id"],
        }
        for vector_id, row in enumerate(active_chunk_rows)
    ]
    stats.vectors = len(mapping_rows)

    metadata = {
        "embedding_provider": adapter.provider_name,
        "embedding_model": adapter.embedding_model_name,
        "embedding_dim": str(dimension),
        "chunk_granularity": granularity,
        "chunk_size": str(chunk_size),
        "chunk_overlap": str(chunk_overlap),
        "vector_count": str(stats.vectors),
        "context_prefix": "title_and_heading_path",
    }

    repo = MetadataRepository(data_dir / METADATA_FILENAME)
    repo.init_schema()
    repo.replace_index_contents(
        documents=document_rows,
        sections=section_rows,
        chunks=chunk_rows,
        mappings=mapping_rows,
        metadata=metadata,
    )
    store.save(data_dir)

    return stats
