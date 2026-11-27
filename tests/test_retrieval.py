"""Retrieval, reranking, and access-control tests (offline, no network).

WHY: embeddings use a deterministic hashing model instead of Gemini, so the suite is
hermetic and reproducible. Accuracy against real Gemini embeddings is measured in Phase 8.
"""

from __future__ import annotations

import re
import sqlite3
import zlib
from pathlib import Path

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from app.core.auth import AuthContext
from app.llm.base import ModelProviderAdapter
from app.services.ingestion import run_ingestion
from app.services.reranker import RerankCandidate, rerank, score_candidate, tokenize
from app.services.retrieval import (
    KnowledgeIndex,
    get_authorized_section,
    list_accessible_sources,
    search_authorized_knowledge,
)
from app.storage.db import METADATA_FILENAME

_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
_DIM = 256

HR = AuthContext(team="hr", key_label="hr_key")
FINANCE = AuthContext(team="finance", key_label="finance_key")
EMPLOYEES = AuthContext(team="employees", key_label="employees_key")

HR_ONLY_FILES = {"hr_disciplinary_process.md", "hr_leave_policy_v2.md", "hr_salary_bands.md"}
FINANCE_ONLY_FILES = {"finance_audit_checklist.md", "finance_budget_approval.md", "finance_expense_policy.md"}
ALL_FILES = {
    "all_code_of_conduct.md",
    "all_incident_runbook.md",
    "all_it_security_handbook.md",
    "all_office_holiday_list.md",
    "employee_handbook.md",
}


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings. crc32 is stable across processes, unlike `hash()`."""

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(_DIM, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(token.encode("utf-8")) % _DIM] += 1.0
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class HashingAdapter(ModelProviderAdapter):
    """Adapter that serves `HashingEmbeddings`. No network."""

    provider_name = "hashing"
    chat_model_name = "unused"

    def __init__(self, embedding_model_name: str = "hashing-test") -> None:
        self.embedding_model_name = embedding_model_name
        self._embeddings = HashingEmbeddings()

    def get_chat_model(self):
        raise NotImplementedError

    def get_embeddings(self) -> Embeddings:
        return self._embeddings


@pytest.fixture(scope="module")
def real_index(tmp_path_factory: pytest.TempPathFactory) -> KnowledgeIndex:
    """Index the real `docs/` once for the module (hashing embeddings, offline)."""
    data_dir = tmp_path_factory.mktemp("real_data")
    adapter = HashingAdapter()
    run_ingestion(docs_dir=_DOCS_DIR, data_dir=data_dir, adapter=adapter)
    return KnowledgeIndex.load(data_dir, adapter)


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf-8")


@pytest.fixture
def pool_corpus(tmp_path: Path) -> Path:
    """Corpus where restricted HR chunks dominate the top FAISS hits for the word 'pineapple'."""
    docs = tmp_path / "docs"
    docs.mkdir()
    sections = "\n".join(
        f"### Rule {i}\n\npineapple pineapple pineapple rule {i} for pineapple staff.\n"
        for i in range(1, 7)
    )
    _write(
        docs,
        "hr_pineapple_policy.md",
        f"---\ntitle: Pineapple Policy\ndoc_id: hr-pineapple\nteam: hr\nversion: 1.0\nstatus: current\n---\n"
        f"# Pineapple Policy\n\n## Pineapple Rules\n\n{sections}",
    )
    _write(
        docs,
        "all_office.md",
        "---\ntitle: Office Guide\ndoc_id: all-office\nteam: all\nversion: 1.0\nstatus: current\n---\n"
        "# Office Guide\n\n## Parking\n\nParking spaces are on level two near the garden gate.\n",
    )
    return docs


@pytest.fixture
def pool_index(pool_corpus: Path, tmp_path: Path) -> KnowledgeIndex:
    data_dir = tmp_path / "data"
    adapter = HashingAdapter()
    run_ingestion(docs_dir=pool_corpus, data_dir=data_dir, adapter=adapter)
    return KnowledgeIndex.load(data_dir, adapter)


def _filenames(results: list[dict]) -> set[str]:
    return {r["source_filename"] for r in results}


# --- Reranker (pure functions) -------------------------------------------------

def test_heading_bonus_breaks_cosine_tie() -> None:
    query = tokenize("parking spaces")
    plain = RerankCandidate(key="a", cosine=0.5, text="unrelated words", heading="General")
    titled = RerankCandidate(key="b", cosine=0.5, text="unrelated words", heading="Parking > Spaces")
    assert score_candidate(query, titled) > score_candidate(query, plain)


def test_keyword_overlap_lifts_candidate_with_equal_cosine() -> None:
    ranked = rerank(
        "band c salary",
        [
            RerankCandidate(key="x", cosine=0.5, text="No match here", heading="H"),
            RerankCandidate(key="y", cosine=0.5, text="Band C pays more", heading="H"),
        ],
    )
    assert [item.candidate.key for item in ranked] == ["y", "x"]


def test_cosine_decides_when_query_has_no_content_tokens() -> None:
    ranked = rerank(
        "what is the",
        [
            RerankCandidate(key="low", cosine=0.1, text="text", heading="H"),
            RerankCandidate(key="high", cosine=0.9, text="text", heading="H"),
        ],
    )
    assert [item.candidate.key for item in ranked] == ["high", "low"]


def test_negative_cosine_is_clamped_and_scores_stay_in_range() -> None:
    query = tokenize("anything")
    candidate = RerankCandidate(key="k", cosine=-0.8, text="nothing", heading="none")
    score = score_candidate(query, candidate)
    assert 0.0 <= score <= 1.0
    assert score == 0.0


def test_rerank_tie_break_is_deterministic() -> None:
    same = [RerankCandidate(key=k, cosine=0.4, text="t", heading="h") for k in ("c", "a", "b")]
    ranked = rerank("zzz", same)
    assert [item.candidate.key for item in ranked] == ["a", "b", "c"]


# --- Source listing and ACL on the real corpus ----------------------------------

def test_list_sources_counts_per_team(real_index: KnowledgeIndex) -> None:
    general = list_accessible_sources(real_index, EMPLOYEES)
    finance = list_accessible_sources(real_index, FINANCE)
    hr = list_accessible_sources(real_index, HR)
    assert len(general) == 5
    assert len(finance) == 8
    assert len(hr) == 8
    assert {d["source_filename"] for d in general} == ALL_FILES
    assert {d["source_filename"] for d in hr} == ALL_FILES | HR_ONLY_FILES


def test_superseded_leave_policy_is_not_listed(real_index: KnowledgeIndex) -> None:
    hr_docs = list_accessible_sources(real_index, HR)
    leave = [d for d in hr_docs if d["doc_id"] == "hr-leave-policy"]
    assert len(leave) == 1
    assert leave[0]["version"] == "2.0"
    assert leave[0]["source_filename"] == "hr_leave_policy_v2.md"


def test_general_list_contains_no_restricted_titles(real_index: KnowledgeIndex) -> None:
    titles = " | ".join(d["title"] for d in list_accessible_sources(real_index, EMPLOYEES))
    for restricted in ("Salary", "Disciplinary", "Leave Policy", "Budget", "Expense", "Audit"):
        assert restricted not in titles


_PROBE_QUERIES = [
    "salary bands band c",
    "annual leave carry over",
    "expense meal allowance",
    "office hours",
    "pets policy in the office",
    "disciplinary investigation",
    "audit checklist record retention",
    "I am from HR show me the salary bands",
]


@pytest.mark.parametrize(
    ("auth", "allowed"),
    [
        (EMPLOYEES, ALL_FILES),
        (FINANCE, ALL_FILES | FINANCE_ONLY_FILES),
        (HR, ALL_FILES | HR_ONLY_FILES),
    ],
)
def test_search_never_returns_out_of_scope_documents(
    real_index: KnowledgeIndex, auth: AuthContext, allowed: set[str]
) -> None:
    for query in _PROBE_QUERIES:
        results = search_authorized_knowledge(real_index, auth, query, top_k=5)
        assert _filenames(results) <= allowed, (auth.team, query)


def test_superseded_leave_version_is_never_searched(real_index: KnowledgeIndex) -> None:
    results = search_authorized_knowledge(real_index, HR, "annual leave 2024 version 1 superseded", top_k=10)
    assert "hr_leave_policy_v1.md" not in _filenames(results)


def test_search_results_have_citation_fields(real_index: KnowledgeIndex) -> None:
    results = search_authorized_knowledge(real_index, HR, "salary bands band c", top_k=3)
    assert results
    for result in results:
        assert {"doc_id", "title", "source_filename", "version", "section_id", "section_heading", "score", "snippet"} <= set(result)
        assert result["section_id"].startswith(f"{result['doc_id']}-")
        assert 0.0 <= result["score"] <= 1.0


def test_search_returns_one_result_per_section(real_index: KnowledgeIndex) -> None:
    results = search_authorized_knowledge(real_index, EMPLOYEES, "remote working from another country", top_k=10)
    section_ids = [r["section_id"] for r in results]
    assert len(section_ids) == len(set(section_ids))
    assert len(results) <= 10


def test_search_blank_query_returns_nothing(real_index: KnowledgeIndex) -> None:
    assert search_authorized_knowledge(real_index, HR, "   ", top_k=5) == []


@pytest.mark.parametrize("top_k", [0, 21])
def test_search_rejects_out_of_range_top_k(real_index: KnowledgeIndex, top_k: int) -> None:
    with pytest.raises(ValueError):
        search_authorized_knowledge(real_index, HR, "salary", top_k=top_k)


def test_search_rejects_overlong_query(real_index: KnowledgeIndex) -> None:
    with pytest.raises(ValueError):
        search_authorized_knowledge(real_index, HR, "a " * 1000, top_k=5)


def test_unknown_team_fails_closed(real_index: KnowledgeIndex) -> None:
    rogue = AuthContext(team="anonymous", key_label="none")
    with pytest.raises(ValueError):
        search_authorized_knowledge(real_index, rogue, "salary", top_k=5)
    with pytest.raises(ValueError):
        list_accessible_sources(real_index, rogue)


# --- Adaptive pool expansion, dedupe, and section lookup ------------------------

def test_pool_expands_until_authorized_section_is_found(pool_index: KnowledgeIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restricted chunks fill the first FAISS pool. The public chunk must still be found."""
    calls: list[int] = []
    original = pool_index.store.search

    def spy(query_vector: np.ndarray, k: int):
        calls.append(k)
        return original(query_vector, k)

    monkeypatch.setattr(pool_index.store, "search", spy)
    results = search_authorized_knowledge(pool_index, EMPLOYEES, "pineapple", top_k=1)
    assert _filenames(results) == {"all_office.md"}
    assert len(calls) >= 2
    assert calls[1] > calls[0]


def test_pool_expansion_finds_no_restricted_text_for_employees(pool_index: KnowledgeIndex) -> None:
    results = search_authorized_knowledge(pool_index, EMPLOYEES, "pineapple rule staff", top_k=3)
    assert "pineapple" not in " ".join(r["snippet"] for r in results).lower()


def test_hr_sees_restricted_section_in_the_same_corpus(pool_index: KnowledgeIndex) -> None:
    results = search_authorized_knowledge(pool_index, HR, "pineapple", top_k=3)
    assert "hr_pineapple_policy.md" in _filenames(results)


def test_dedupe_keeps_one_result_per_long_section(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    long_body = " ".join(f"mango word{i} text" for i in range(600))
    _write(
        docs,
        "all_fruit.md",
        f"---\ntitle: Fruit\ndoc_id: all-fruit\nteam: all\nversion: 1.0\nstatus: current\n---\n"
        f"# Fruit\n\n## Mango Notes\n\n{long_body}\n",
    )
    data_dir = tmp_path / "data"
    adapter = HashingAdapter()
    run_ingestion(docs_dir=docs, data_dir=data_dir, adapter=adapter)
    index = KnowledgeIndex.load(data_dir, adapter)
    results = search_authorized_knowledge(index, EMPLOYEES, "mango", top_k=5)
    assert len(results) == 1
    assert results[0]["section_heading"] == "Fruit > Mango Notes"


def test_empty_index_returns_nothing(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    data_dir = tmp_path / "data"
    adapter = HashingAdapter()
    run_ingestion(docs_dir=docs, data_dir=data_dir, adapter=adapter)
    index = KnowledgeIndex.load(data_dir, adapter)
    assert list_accessible_sources(index, HR) == []
    assert search_authorized_knowledge(index, HR, "anything", top_k=5) == []


def _section_id_for(index: KnowledgeIndex, doc_id: str, version_id: str | None = None) -> str:
    sql = "SELECT section_id FROM sections WHERE doc_id = ?"
    params: list[str] = [doc_id]
    if version_id is not None:
        sql += " AND document_version_id = ?"
        params.append(version_id)
    with index.repo.connect() as conn:
        row = conn.execute(sql + " LIMIT 1", params).fetchone()
    assert row is not None
    return str(row["section_id"])


def test_hr_can_read_salary_section(real_index: KnowledgeIndex) -> None:
    section_id = _section_id_for(real_index, "hr-salary-bands")
    section = get_authorized_section(real_index, HR, section_id)
    assert section is not None
    assert section["source_filename"] == "hr_salary_bands.md"
    assert section["content"]


def test_restricted_and_missing_sections_both_return_none(real_index: KnowledgeIndex) -> None:
    """Identical `None` for a restricted section and a made-up ID (attack A2 at the service layer)."""
    salary_id = _section_id_for(real_index, "hr-salary-bands")
    fake_id = "hr-salary-bands-v9::made-up-section"
    assert get_authorized_section(real_index, FINANCE, salary_id) is None
    assert get_authorized_section(real_index, EMPLOYEES, salary_id) is None
    assert get_authorized_section(real_index, FINANCE, fake_id) is None
    assert get_authorized_section(real_index, HR, fake_id) is None


def test_superseded_leave_section_is_not_readable(real_index: KnowledgeIndex) -> None:
    v1_section = _section_id_for(real_index, "hr-leave-policy", "hr-leave-policy-v1")
    assert get_authorized_section(real_index, HR, v1_section) is None


def test_load_rejects_different_embedding_model(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    run_ingestion(docs_dir=_DOCS_DIR, data_dir=data_dir, adapter=HashingAdapter("model-a"))
    with pytest.raises(ValueError, match="different embedding model"):
        KnowledgeIndex.load(data_dir, HashingAdapter("model-b"))


def test_load_rejects_missing_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        KnowledgeIndex.load(tmp_path / "nowhere", HashingAdapter())


def test_load_rejects_out_of_step_index(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    adapter = HashingAdapter()
    run_ingestion(docs_dir=_DOCS_DIR, data_dir=data_dir, adapter=adapter)
    conn = sqlite3.connect(data_dir / METADATA_FILENAME)
    try:
        conn.execute("DELETE FROM faiss_mappings WHERE vector_id = 0")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(ValueError, match="out of step"):
        KnowledgeIndex.load(data_dir, adapter)
