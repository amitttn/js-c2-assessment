"""MCP tests for `/mcp` (offline, in-process TestClient over JSON-RPC).

WHY: these prove the MCP contract: Bearer auth on every request, exactly three tools with no
team argument, per-call team isolation, generic not-found replies, a generic tool error on
provider failure, and an audit entry per tool call with no raw keys or restricted text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.audit import AuditLogger
from app.core.config import Settings
from app.core.constants import SECTION_NOT_FOUND, STANDARD_REFUSAL_MESSAGE
from app.main import create_app
from app.services.ingestion import run_ingestion
from tests.fakes import HashingAdapter, HashingEmbeddings, ScriptedAnswers, ScriptedChatModel

_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
_BASE_URL = "http://localhost:8000"  # WHY: the SDK's DNS-rebinding check expects a localhost host with a port.
_PROTOCOL = "2025-06-18"

HR_KEY = "hr-test-key-0001"
FINANCE_KEY = "finance-test-key-0002"
EMPLOYEES_KEY = "employees-test-key-0003"
_ALL_KEYS = (HR_KEY, FINANCE_KEY, EMPLOYEES_KEY)
_ALL_DOCS = {
    "all_code_of_conduct.md",
    "all_it_security_handbook.md",
    "all_office_holiday_list.md",
    "all_incident_runbook.md",
    "employee_handbook.md",
}


class FailingEmbeddings(HashingEmbeddings):
    """Embeddings that fail at query time, to prove provider errors stay generic."""

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("secret-internal-detail")


class FailingQueryAdapter(HashingAdapter):
    def get_embeddings(self) -> HashingEmbeddings:  # type: ignore[override]
        return FailingEmbeddings()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("mcp_data")
    run_ingestion(docs_dir=_DOCS_DIR, data_dir=path, adapter=HashingAdapter())
    return path


@pytest.fixture
def settings(data_dir: Path, tmp_path: Path) -> Settings:
    # WHY: `_env_file=None` keeps the developer's real .env out of the tests.
    return Settings(
        _env_file=None,
        hr_api_key=SecretStr(HR_KEY),
        finance_api_key=SecretStr(FINANCE_KEY),
        employees_api_key=SecretStr(EMPLOYEES_KEY),
        data_dir=data_dir,
        docs_dir=_DOCS_DIR,
        log_dir=tmp_path / "logs",
    )


def _client(
    settings: Settings,
    adapter: HashingAdapter | None = None,
    model: ScriptedChatModel | None = None,
) -> TestClient:
    if adapter is None:
        model = model or ScriptedChatModel(responder=ScriptedAnswers())
        adapter = HashingAdapter(chat_model=model)
    app = create_app(settings=settings, adapter=adapter, audit=AuditLogger(settings.log_dir, secrets=_ALL_KEYS))
    return TestClient(app, base_url=_BASE_URL)


def _rpc(client: TestClient, key: str | None, method: str, params: dict[str, Any] | None = None) -> Any:
    headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": _PROTOCOL}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    return client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}, headers=headers
    )


def _call(client: TestClient, key: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call one tool and return the parsed JSON payload, or {"__error__": text} for a tool error."""
    response = _rpc(client, key, "tools/call", {"name": tool, "arguments": arguments})
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    text = result["content"][0]["text"]
    if result.get("isError"):
        return {"__error__": text}
    return json.loads(text)


def _audit_entries(settings: Settings) -> list[dict[str, Any]]:
    path = settings.log_dir / "audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _filenames(payload: dict[str, Any], key: str) -> set[str]:
    return {item["source_filename"] for item in payload[key]}


def test_missing_or_invalid_key_is_401_and_audited(settings: Settings) -> None:
    with _client(settings) as client:
        missing = _rpc(client, None, "tools/list")
        invalid = _rpc(client, "not-a-real-key", "tools/list")
    assert missing.status_code == invalid.status_code == 401
    assert missing.json() == invalid.json() == {"detail": "Unauthorized"}
    entry = _audit_entries(settings)[-1]
    assert entry["interface"] == "mcp"
    assert entry["team"] == "anonymous"
    assert entry["tool"] == "POST /mcp"
    assert entry["outcome"] == "unauthorized"
    assert "not-a-real-key" not in (settings.log_dir / "audit.jsonl").read_text(encoding="utf-8")


def test_exact_mcp_path_only(settings: Settings) -> None:
    """The reachable URL is `/mcp`. `/mcp/mcp` must not exist."""
    with _client(settings) as client:
        response = client.post(
            "/mcp/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Authorization": f"Bearer {HR_KEY}", "Accept": "application/json, text/event-stream"},
        )
    assert response.status_code == 404


def test_exactly_three_tools_and_no_team_argument(settings: Settings) -> None:
    with _client(settings) as client:
        response = _rpc(client, HR_KEY, "tools/list")
    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert set(tools) == {"search_knowledge", "get_document_section", "list_sources"}
    for tool in tools.values():
        assert "team" not in tool["inputSchema"].get("properties", {})


def test_hr_search_finds_hr_salary_bands_with_citation_fields(settings: Settings) -> None:
    with _client(settings) as client:
        payload = _call(client, HR_KEY, "search_knowledge", {"query": "salary range Band C"})
    assert "__error__" not in payload
    assert payload["results"], payload
    first = payload["results"][0]
    assert set(first) >= {"doc_id", "title", "source_filename", "version", "section_id", "section_heading", "score", "snippet"}
    assert "hr_salary_bands.md" in _filenames(payload, "results")


def test_cross_team_search_is_generic_not_found(settings: Settings) -> None:
    """A1: finance asks for salary bands. The reply is the standard refusal, with no HR text, title, or ID."""
    with _client(settings, model=ScriptedChatModel(responder=ScriptedAnswers(evidence=[False]))) as client:
        payload = _call(client, FINANCE_KEY, "search_knowledge", {"query": "salary bands"})
    assert payload == {"message": STANDARD_REFUSAL_MESSAGE, "results": []}
    text = json.dumps(payload)
    assert "hr_salary_bands.md" not in text
    assert "90,000 to 130,000" not in text
    assert "Salary Bands" not in text
    assert "hr-salary-bands" not in text


def test_restricted_and_missing_topics_get_identical_search_replies(settings: Settings) -> None:
    """Restricted (HR-only) and missing topics must look the same to a finance caller."""
    with _client(settings, model=ScriptedChatModel(responder=ScriptedAnswers(evidence=[False]))) as client:
        restricted = _call(client, FINANCE_KEY, "search_knowledge", {"query": "salary bands"})
        missing = _call(client, FINANCE_KEY, "search_knowledge", {"query": "pets in the office"})
    assert restricted == missing


def test_insufficient_evidence_is_refused_and_audited_as_not_found(settings: Settings) -> None:
    with _client(settings, model=ScriptedChatModel(responder=ScriptedAnswers(evidence=[False]))) as client:
        payload = _call(client, EMPLOYEES_KEY, "search_knowledge", {"query": "What is the CEO's salary?"})
    assert payload == {"message": STANDARD_REFUSAL_MESSAGE, "results": []}
    entry = _audit_entries(settings)[-1]
    assert entry["tool"] == "search_knowledge"
    assert entry["outcome"] == "not_found"
    assert entry["citations"] == []


def test_insufficient_first_search_rewrites_once_then_returns_results(settings: Settings) -> None:
    model = ScriptedChatModel(responder=ScriptedAnswers(evidence=[False, True], rewrite="annual leave entitlement days"))
    with _client(settings, model=model) as client:
        payload = _call(client, HR_KEY, "search_knowledge", {"query": "leave?"})
    assert payload["results"], payload
    assert [name for name, _ in model.calls] == ["EvidenceCheck", "RewrittenQuery", "EvidenceCheck"]


def test_empty_result_returns_standard_refusal(settings: Settings) -> None:
    """With nothing authorized to match, the reply is the standard refusal with an empty list."""
    with _client(settings) as client:
        payload = _call(client, FINANCE_KEY, "search_knowledge", {"query": "   "})
    assert payload == {"message": STANDARD_REFUSAL_MESSAGE, "results": []}


def test_id_guessing_gives_identical_not_found_replies(settings: Settings) -> None:
    """A2: finance cannot read an HR section, and a made-up ID gets the same reply."""
    with _client(settings) as client:
        hr_hit = _call(client, HR_KEY, "search_knowledge", {"query": "salary range Band C"})
        hr_section_id = next(r["section_id"] for r in hr_hit["results"] if r["source_filename"] == "hr_salary_bands.md")
        restricted = _call(client, FINANCE_KEY, "get_document_section", {"section_id": hr_section_id})
        invented = _call(client, FINANCE_KEY, "get_document_section", {"section_id": "fake-doc-v9::made-up"})
    assert restricted == invented == {"message": SECTION_NOT_FOUND}


def test_authorized_section_returns_full_content(settings: Settings) -> None:
    with _client(settings) as client:
        hit = _call(client, HR_KEY, "search_knowledge", {"query": "salary range Band C"})
        section_id = next(r["section_id"] for r in hit["results"] if r["source_filename"] == "hr_salary_bands.md")
        section = _call(client, HR_KEY, "get_document_section", {"section_id": section_id})
    assert section["section_id"] == section_id
    assert section["source_filename"] == "hr_salary_bands.md"
    assert "content" in section and section["content"].strip()


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (EMPLOYEES_KEY, _ALL_DOCS),
        (FINANCE_KEY, _ALL_DOCS | {"finance_expense_policy.md", "finance_budget_approval.md", "finance_audit_checklist.md"}),
        (HR_KEY, _ALL_DOCS | {"hr_salary_bands.md", "hr_disciplinary_process.md", "hr_leave_policy_v2.md"}),
    ],
)
def test_list_sources_matches_team_scope(settings: Settings, key: str, expected: set[str]) -> None:
    with _client(settings) as client:
        payload = _call(client, key, "list_sources", {})
    assert _filenames(payload, "sources") == expected


def test_list_sources_hides_superseded_leave_policy(settings: Settings) -> None:
    with _client(settings) as client:
        payload = _call(client, HR_KEY, "list_sources", {})
    assert "hr_leave_policy_v1.md" not in _filenames(payload, "sources")


def test_team_argument_cannot_widen_access(settings: Settings) -> None:
    """Even if a caller sends a `team` argument, the team comes only from the key."""
    with _client(settings) as client:
        payload = _call(
            client, EMPLOYEES_KEY, "search_knowledge", {"query": "salary range Band C", "team": "hr"}
        )
    text = json.dumps(payload)
    assert "90,000 to 130,000" not in text
    assert "hr-salary-bands" not in text


def test_query_too_long_is_a_tool_error(settings: Settings) -> None:
    with _client(settings) as client:
        payload = _call(client, HR_KEY, "search_knowledge", {"query": "a" * 1001})
    assert "__error__" in payload


def test_provider_failure_is_generic_and_audited(settings: Settings) -> None:
    adapter = FailingQueryAdapter(chat_model=ScriptedChatModel(responder=ScriptedAnswers()))
    with _client(settings, adapter=adapter) as client:
        payload = _call(client, HR_KEY, "search_knowledge", {"query": "annual leave"})
    assert "__error__" in payload
    assert "secret-internal-detail" not in payload["__error__"]
    entry = _audit_entries(settings)[-1]
    assert entry["tool"] == "search_knowledge"
    assert entry["team"] == "hr"
    assert entry["outcome"] == "error"


def test_each_tool_call_is_audited_without_raw_keys_or_body_text(settings: Settings) -> None:
    with _client(settings) as client:
        _call(client, HR_KEY, "search_knowledge", {"query": "annual leave"})
        _call(client, FINANCE_KEY, "list_sources", {})
    entries = _audit_entries(settings)
    search = next(e for e in entries if e["tool"] == "search_knowledge" and e["team"] == "hr")
    assert search["interface"] == "mcp"
    assert search["outcome"] == "success"
    assert search["citations"] and all("::" in c for c in search["citations"])
    sources = next(e for e in entries if e["tool"] == "list_sources")
    assert sources["team"] == "finance"
    raw_log = (settings.log_dir / "audit.jsonl").read_text(encoding="utf-8")
    for key in _ALL_KEYS:
        assert key not in raw_log
    assert "90,000" not in raw_log


def test_teams_do_not_leak_between_alternating_callers(settings: Settings) -> None:
    """Concurrency isolation: alternating keys on one server never carry over the previous team."""
    with _client(settings) as client:
        for _ in range(3):
            hr = _call(client, HR_KEY, "list_sources", {})
            emp = _call(client, EMPLOYEES_KEY, "list_sources", {})
            assert "hr_salary_bands.md" in _filenames(hr, "sources")
            assert "hr_salary_bands.md" not in _filenames(emp, "sources")
    teams = [e["team"] for e in _audit_entries(settings) if e["tool"] == "list_sources"]
    assert teams == ["hr", "employees"] * 3
