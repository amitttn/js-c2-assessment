"""Ingestion pipeline tests: ACL, versioning, section IDs, idempotency (offline)."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pytest
from langchain_core.embeddings import Embeddings, FakeEmbeddings

from app.core.auth import AuthContext
from app.core.config import Settings
from app.core.constants import SCOPE_ALL, TEAM_FINANCE, TEAM_HR
from app.core.text import slugify, version_to_suffix
from app.llm.base import ModelProviderAdapter
from app.services.ingestion import (
    access_scope_from_filename,
    assign_active_versions,
    contextualize_for_embedding,
    discover_markdown_files,
    parse_document_file,
    parse_sections,
    run_ingestion,
    split_section_chunks,
)
from app.services.retrieval import KnowledgeIndex, search_authorized_knowledge
from app.storage.db import METADATA_FILENAME, MetadataRepository
from app.storage.vector_store import FaissVectorStore, FAISS_INDEX_FILENAME

_EMBED_DIM = 8
_EXPECTED_DOC_FILES = 12
_EXPECTED_ACTIVE_VERSIONS = 11


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


class FakeIngestAdapter(ModelProviderAdapter):
    """Fixed-dimension embeddings for ingest tests (no network)."""

    provider_name = "fake"
    chat_model_name = "unused"
    embedding_model_name = "fake-embed"

    def __init__(self, size: int = _EMBED_DIM) -> None:
        self._embeddings = FakeEmbeddings(size=size)

    def get_chat_model(self):
        raise NotImplementedError

    def get_embeddings(self) -> Embeddings:
        return self._embeddings


@pytest.fixture
def docs_dir() -> Path:
    """Project knowledge-base directory."""
    root = Path(__file__).resolve().parents[1]
    return root / "docs"


@pytest.fixture
def ingest_adapter() -> FakeIngestAdapter:
    return FakeIngestAdapter()


@pytest.fixture
def data_tmp(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.mark.parametrize(
    ("filename", "scope"),
    [
        ("hr_leave_policy_v2.md", TEAM_HR),
        ("finance_expense_policy.md", TEAM_FINANCE),
        ("all_code_of_conduct.md", SCOPE_ALL),
        ("employee_handbook.md", SCOPE_ALL),
    ],
)
def test_access_scope_from_filename(filename: str, scope: str) -> None:
    assert access_scope_from_filename(filename) == scope


def test_discover_markdown_file_count(docs_dir: Path) -> None:
    files = discover_markdown_files(docs_dir)
    assert len(files) == _EXPECTED_DOC_FILES
    assert all(p.suffix == ".md" for p in files)
    assert "test_questions_all.md" not in {p.name for p in files}


def test_leave_policy_versioning_and_section_ids(docs_dir: Path) -> None:
    warnings: list[str] = []
    v1 = parse_document_file(docs_dir / "hr_leave_policy_v1.md", warnings)
    v2 = parse_document_file(docs_dir / "hr_leave_policy_v2.md", warnings)
    assert v1 is not None and v2 is not None
    assert v1.doc_id == v2.doc_id == "hr-leave-policy"
    assert v1.document_version_id == "hr-leave-policy-v1"
    assert v2.document_version_id == "hr-leave-policy-v2"

    docs = [v1, v2]
    assign_active_versions(docs)
    assert v2.is_active is True
    assert v1.is_active is False

    sections_v2 = parse_sections(v2.body, v2.document_version_id, "subsection")
    annual = next(s for s in sections_v2 if "Annual Leave" in s.heading)
    assert annual.section_id == f"hr-leave-policy-v2::{slugify('Leave Policy > Annual Leave')}"

    sections_v1 = parse_sections(v1.body, v1.document_version_id, "subsection")
    annual_v1 = next(s for s in sections_v1 if "Annual Leave" in s.heading)
    assert annual_v1.section_id == f"hr-leave-policy-v1::{slugify('Leave Policy (Old Version) > Annual Leave')}"
    assert annual_v1.section_id != annual.section_id


def test_version_to_suffix_examples() -> None:
    assert version_to_suffix("2.0") == "v2"
    assert version_to_suffix("1.4") == "v1-4"
    assert version_to_suffix("1.0") == "v1"


def test_split_section_chunks_overlap_and_single_chunk() -> None:
    short = split_section_chunks("hello", chunk_size=50, overlap=5)
    assert short == ["hello"]

    long_text = "word " * 400
    chunks = split_section_chunks(long_text, chunk_size=200, overlap=30)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_run_ingestion_counts_and_active_versions(docs_dir: Path, data_tmp: Path, ingest_adapter: FakeIngestAdapter) -> None:
    stats = run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    assert stats.files_ingested == _EXPECTED_DOC_FILES
    assert stats.documents == _EXPECTED_DOC_FILES
    assert stats.active_documents == _EXPECTED_ACTIVE_VERSIONS
    assert stats.sections > 0
    assert stats.chunks > 0
    assert stats.vectors > 0

    repo = MetadataRepository(data_tmp / METADATA_FILENAME)
    assert repo.count_documents() == _EXPECTED_DOC_FILES
    assert repo.count_active_documents() == _EXPECTED_ACTIVE_VERSIONS
    assert repo.count_faiss_vectors() == repo.count_chunks() - _count_inactive_chunks(repo)

    meta = repo.get_index_metadata()
    assert meta["embedding_provider"] == "fake"
    assert int(meta["embedding_dim"]) == _EMBED_DIM

    leave_versions = repo.list_document_versions_for_doc_id("hr-leave-policy")
    assert len(leave_versions) == 2
    active = [row for row in leave_versions if row["is_active"] == 1]
    assert len(active) == 1
    assert active[0]["document_version_id"] == "hr-leave-policy-v2"

    assert (data_tmp / FAISS_INDEX_FILENAME).is_file()


def _count_inactive_chunks(repo: MetadataRepository) -> int:
    with repo.connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM chunks
            JOIN documents USING (document_version_id)
            WHERE documents.is_active = 0
            """
        ).fetchone()
    return int(row["c"]) if row else 0


def test_ingestion_idempotent_no_duplicate_rows(docs_dir: Path, data_tmp: Path, ingest_adapter: FakeIngestAdapter) -> None:
    first = run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    repo = MetadataRepository(data_tmp / METADATA_FILENAME)
    docs_after_first = repo.count_documents()
    chunks_after_first = repo.count_chunks()
    vectors_after_first = repo.count_faiss_vectors()

    second = run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    assert second.documents == first.documents
    assert repo.count_documents() == docs_after_first
    assert repo.count_chunks() == chunks_after_first
    assert repo.count_faiss_vectors() == vectors_after_first


def test_faiss_store_roundtrip() -> None:
    dim = 4
    store = FaissVectorStore(dim)
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.build(vectors)
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    scores, indices = store.search(query, k=2)
    assert indices.shape == (1, 2)
    assert int(indices[0][0]) == 0
    assert scores[0][0] > scores[0][1]


def test_chapter_granularity_handbook_has_fewer_sections_than_subsection(docs_dir: Path) -> None:
    warnings: list[str] = []
    handbook = parse_document_file(docs_dir / "employee_handbook.md", warnings)
    assert handbook is not None
    chapter_sections = parse_sections(handbook.body, handbook.document_version_id, "chapter")
    subsection_sections = parse_sections(handbook.body, handbook.document_version_id, "subsection")
    assert len(chapter_sections) < len(subsection_sections)
    assert len(chapter_sections) >= 20
    assert len(subsection_sections) >= 80


# --- Review fixes -----------------------------------------------------------

_FRONTMATTER_TEMPLATE = (
    "---\ntitle: X\ndoc_id: x-doc\n{extra}version: {version}\nstatus: current\n---\n# X\n\n## A\n\nSome text.\n"
)


def _write_doc(directory: Path, name: str, *, extra: str = "", version: str = "1.0") -> Path:
    path = directory / name
    path.write_text(_FRONTMATTER_TEMPLATE.format(extra=extra, version=version), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("disciplinary_notes.md", "team: hr\n"),  # unprefixed file that claims HR
        ("notes.md", "confidentiality: Finance only\n"),  # unprefixed file with a finance marker
        ("hr_policy.md", "team: all\n"),  # HR-prefixed file that claims everyone
        ("finance_memo.md", "team: hr\nconfidentiality: HR only\n"),  # two files disagree
    ],
)
def test_frontmatter_conflicting_with_filename_is_rejected(tmp_path: Path, name: str, extra: str) -> None:
    """A conflict raises instead of quietly broadening (or narrowing) access."""
    path = _write_doc(tmp_path, name, extra=extra)

    with pytest.raises(ValueError, match="ingestion refuses to guess"):
        parse_document_file(path, [])


def test_consistent_frontmatter_is_accepted(tmp_path: Path) -> None:
    """Matching frontmatter and filename parse normally."""
    hr = parse_document_file(_write_doc(tmp_path, "hr_policy.md", extra="team: hr\nconfidentiality: HR only\n"), [])
    plain = parse_document_file(_write_doc(tmp_path, "handbook.md", extra="team: general\n"), [])

    assert hr is not None and hr.access_scope == "hr"
    assert plain is not None and plain.access_scope == "all"


def test_conflicting_file_writes_nothing_to_disk(tmp_path: Path, ingest_adapter: FakeIngestAdapter) -> None:
    """One bad file aborts the whole run before any SQLite or FAISS write."""
    docs = tmp_path / "docs"
    docs.mkdir()
    _write_doc(docs, "disciplinary_notes.md", extra="team: hr\nconfidentiality: HR only\n")
    data = tmp_path / "data"

    with pytest.raises(ValueError):
        run_ingestion(docs_dir=docs, data_dir=data, adapter=ingest_adapter)

    assert not (data / METADATA_FILENAME).exists()
    assert not (data / FAISS_INDEX_FILENAME).exists()


def test_duplicate_document_version_is_rejected(tmp_path: Path, ingest_adapter: FakeIngestAdapter) -> None:
    """Two files resolving to the same version ID fail fast instead of hitting a PK error."""
    docs = tmp_path / "docs"
    docs.mkdir()
    _write_doc(docs, "hr_one.md", extra="team: hr\n")
    _write_doc(docs, "hr_two.md", extra="team: hr\n")

    with pytest.raises(ValueError, match="both map to document_version_id"):
        run_ingestion(docs_dir=docs, data_dir=tmp_path / "data", adapter=ingest_adapter)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.0", "v2"),
        ("2.1", "v2-1"),
        ("2.10", "v2-10"),
        ("1.4", "v1-4"),
        ("1.0.0", "v1"),
        ("1.0.1", "v1-0-1"),
    ],
)
def test_version_suffix_keeps_distinct_versions_distinct(version: str, expected: str) -> None:
    """`2.10` must not collide with `2.1` (the old rstrip bug)."""
    from app.core.text import version_to_suffix

    assert version_to_suffix(version) == expected


def test_dotted_versions_stay_strings_in_frontmatter(tmp_path: Path) -> None:
    """YAML must not turn `version: 1.10` into the float 1.1."""
    doc = parse_document_file(_write_doc(tmp_path, "handbook.md", version="1.10"), [])

    assert doc is not None
    assert doc.version == "1.10"
    assert doc.document_version_id == "x-doc-v1-10"


def test_contextualize_for_embedding_adds_title_and_heading() -> None:
    """The embedded text carries the topic words that the chunk body may omit."""
    text = contextualize_for_embedding("Salary Bands", "Band Structure", "Band C: 90,000 to 130,000 USD")

    assert text.startswith("Salary Bands > Band Structure\n\n")
    assert text.endswith("Band C: 90,000 to 130,000 USD")


def test_stored_chunk_text_is_not_prefixed(docs_dir: Path, data_tmp: Path, ingest_adapter: FakeIngestAdapter) -> None:
    """Citations and display text stay clean; only the embedding input is prefixed."""
    run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    repo = MetadataRepository(data_tmp / METADATA_FILENAME)
    with repo.connect() as conn:
        text = conn.execute(
            "SELECT text FROM chunks WHERE section_id = 'hr-leave-policy-v2::leave-policy-annual-leave'"
        ).fetchone()[0]

    assert not text.startswith("Leave Policy >")


class _FailingEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("quota exhausted (simulated, non-transient)")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("quota exhausted (simulated, non-transient)")


class _FailingAdapter(FakeIngestAdapter):
    def get_embeddings(self) -> Embeddings:
        return _FailingEmbeddings()


def test_embedding_failure_leaves_existing_index_untouched(
    docs_dir: Path, data_tmp: Path, ingest_adapter: FakeIngestAdapter
) -> None:
    """If embedding fails mid-run, the previous SQLite and FAISS state is still intact."""
    run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    repo = MetadataRepository(data_tmp / METADATA_FILENAME)
    before = (repo.count_documents(), repo.count_chunks(), repo.count_faiss_vectors())
    before_ntotal = faiss.read_index(str(data_tmp / FAISS_INDEX_FILENAME)).ntotal

    with pytest.raises(RuntimeError):
        run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=_FailingAdapter())

    assert (repo.count_documents(), repo.count_chunks(), repo.count_faiss_vectors()) == before
    assert faiss.read_index(str(data_tmp / FAISS_INDEX_FILENAME)).ntotal == before_ntotal


def test_failed_first_run_creates_no_partial_state(docs_dir: Path, data_tmp: Path) -> None:
    """A first-time embedding failure leaves no metadata DB and no index file behind."""
    with pytest.raises(RuntimeError):
        run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=_FailingAdapter())

    assert not (data_tmp / METADATA_FILENAME).exists()
    assert not (data_tmp / FAISS_INDEX_FILENAME).exists()


def test_index_metadata_records_vector_count(docs_dir: Path, data_tmp: Path, ingest_adapter: FakeIngestAdapter) -> None:
    """`vector_count` matches the FAISS and mapping counts, so Phase 4 can verify consistency."""
    stats = run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    repo = MetadataRepository(data_tmp / METADATA_FILENAME)

    assert int(repo.get_index_metadata()["vector_count"]) == stats.vectors == repo.count_faiss_vectors()
    assert faiss.read_index(str(data_tmp / FAISS_INDEX_FILENAME)).ntotal == stats.vectors

def test_only_active_leave_policy_version_is_searchable(docs_dir: Path, data_tmp: Path, ingest_adapter: FakeIngestAdapter) -> None:
    """v1 is stored but never embedded, so no search can return it, whatever the query (Phase 8)."""
    run_ingestion(docs_dir=docs_dir, data_dir=data_tmp, adapter=ingest_adapter)
    index = KnowledgeIndex.load(data_tmp, ingest_adapter)
    auth = AuthContext(team="hr", key_label="hr_key")
    for query in ("annual leave carry over", "leave entitlement days", "old version 20 days of leave"):
        results = search_authorized_knowledge(index, auth, query, top_k=5)
        assert results
        assert all(r["source_filename"] != "hr_leave_policy_v1.md" for r in results)
