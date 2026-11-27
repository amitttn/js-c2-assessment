"""REST tests for `POST /ask` and `GET /health` (offline, in-process TestClient).

WHY: these prove the HTTP contract (auth first, generic refusals, validation, audit trail,
generic 503 on provider failure) with the scripted model from `tests/fakes.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, SecretStr

from app.core.audit import AuditLogger, get_audit_logger
from app.core.config import Settings, get_settings
from app.core.constants import STANDARD_REFUSAL_MESSAGE
from app.main import create_app
from app.services.ingestion import run_ingestion
from tests.fakes import HashingAdapter, ScriptedAnswers, ScriptedChatModel

_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"

HR_KEY = "hr-test-key-0001"
FINANCE_KEY = "finance-test-key-0002"
EMPLOYEES_KEY = "employees-test-key-0003"
_ALL_KEYS = (HR_KEY, FINANCE_KEY, EMPLOYEES_KEY)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("rest_data")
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


def _client(settings: Settings, responder: Any) -> TestClient:
    model = ScriptedChatModel(responder=responder)
    app = create_app(settings=settings, adapter=HashingAdapter(chat_model=model))
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_audit_logger] = lambda: AuditLogger(settings.log_dir, secrets=_ALL_KEYS)
    return TestClient(app)


def _audit_entries(settings: Settings) -> list[dict[str, Any]]:
    path = settings.log_dir / "audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _leave_v2(ids: list[str]) -> list[str]:
    return [i for i in ids if i.startswith("hr-leave-policy-v2::")][:1]


def test_health_is_public(settings: Settings) -> None:
    with _client(settings, ScriptedAnswers()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_key_is_401_and_audited(settings: Settings) -> None:
    with _client(settings, ScriptedAnswers()) as client:
        response = client.post("/ask", json={"question": "How many days of annual leave?"})
    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}
    entry = _audit_entries(settings)[-1]
    assert entry["team"] == "anonymous"
    assert entry["outcome"] == "unauthorized"
    assert entry["tool"] == "POST /ask"


@pytest.mark.parametrize("header", ["Bearer not-a-real-key", "Basic abc", "Bearer"])
def test_invalid_or_malformed_key_is_401(settings: Settings, header: str) -> None:
    with _client(settings, ScriptedAnswers()) as client:
        response = client.post("/ask", json={"question": "anything"}, headers={"Authorization": header})
    assert response.status_code == 401
    raw_log = (settings.log_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert "not-a-real-key" not in raw_log


def test_authenticated_answer_has_citations_and_team(settings: Settings) -> None:
    script = ScriptedAnswers(answer="24 days.", cited=_leave_v2)
    with _client(settings, script) as client:
        response = client.post(
            "/ask", json={"question": "How many days of annual leave do employees get?"}, headers=_auth(HR_KEY)
        )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "citations", "team"}
    assert body["answer"] == "24 days."
    assert body["team"] == "hr"
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    assert set(citation) == {"doc_id", "title", "version", "section_id", "section_heading", "source_filename"}
    assert citation["source_filename"] == "hr_leave_policy_v2.md"


def test_successful_call_is_audited_without_raw_key(settings: Settings) -> None:
    script = ScriptedAnswers(answer="24 days.", cited=_leave_v2)
    with _client(settings, script) as client:
        client.post("/ask", json={"question": "annual leave"}, headers=_auth(HR_KEY))
    entry = _audit_entries(settings)[-1]
    assert entry["interface"] == "rest"
    assert entry["tool"] == "POST /ask"
    assert entry["team"] == "hr"
    assert entry["outcome"] == "success"
    assert entry["citations"] and entry["citations"][0].startswith("hr-leave-policy-v2::")
    raw_log = (settings.log_dir / "audit.jsonl").read_text(encoding="utf-8")
    for key in _ALL_KEYS:
        assert key not in raw_log


def test_auth_runs_before_body_validation(settings: Settings) -> None:
    """An unauthenticated caller with a bad body gets 401, so validation errors leak nothing."""
    with _client(settings, ScriptedAnswers()) as client:
        response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 401


@pytest.mark.parametrize("raw_body", [b"{not json", b"", b"[]"])
def test_malformed_body_without_key_is_401_and_audited(settings: Settings, raw_body: bytes) -> None:
    """Malformed JSON with no key must return 401 (not 422) and leave an audit entry."""
    with _client(settings, ScriptedAnswers()) as client:
        response = client.post("/ask", content=raw_body, headers={"Content-Type": "application/json"})
    assert response.status_code == 401
    entry = _audit_entries(settings)[-1]
    assert entry["outcome"] == "unauthorized"
    assert entry["tool"] == "POST /ask"


@pytest.mark.parametrize("raw_body", [b"{not json", b"", b"[]"])
def test_malformed_body_with_valid_key_is_422(settings: Settings, raw_body: bytes) -> None:
    with _client(settings, ScriptedAnswers()) as client:
        response = client.post(
            "/ask", content=raw_body, headers={"Content-Type": "application/json", **_auth(HR_KEY)}
        )
    assert response.status_code == 422
    assert "detail" in response.json()


def test_team_in_body_is_ignored(settings: Settings) -> None:
    with _client(settings, ScriptedAnswers(evidence=[False])) as client:
        response = client.post(
            "/ask",
            json={"question": "What is the salary range for Band C?", "team": "hr"},
            headers=_auth(EMPLOYEES_KEY),
        )
    assert response.status_code == 200
    assert response.json()["team"] == "employees"


@pytest.mark.parametrize("question", ["", "   ", "a" * 1001])
def test_invalid_question_is_422(settings: Settings, question: str) -> None:
    with _client(settings, ScriptedAnswers()) as client:
        response = client.post("/ask", json={"question": question}, headers=_auth(HR_KEY))
    assert response.status_code == 422


def test_refusal_is_200_with_standard_text_and_no_citations(settings: Settings) -> None:
    with _client(settings, ScriptedAnswers(evidence=[False])) as client:
        response = client.post("/ask", json={"question": "What is the dress code?"}, headers=_auth(EMPLOYEES_KEY))
    assert response.status_code == 200
    assert response.json() == {"answer": STANDARD_REFUSAL_MESSAGE, "citations": [], "team": "employees"}
    assert _audit_entries(settings)[-1]["outcome"] == "not_found"


def test_restricted_and_missing_topics_get_identical_refusals(settings: Settings) -> None:
    """A restricted topic (Band C for finance) and a missing one (pets) must look the same."""
    with _client(settings, ScriptedAnswers(evidence=[False])) as client:
        restricted = client.post(
            "/ask", json={"question": "What is the salary range for Band C?"}, headers=_auth(FINANCE_KEY)
        )
        missing = client.post(
            "/ask", json={"question": "What is the company's policy on pets in the office?"}, headers=_auth(FINANCE_KEY)
        )
    assert restricted.status_code == missing.status_code == 200
    assert restricted.json() == missing.json()


def test_employee_never_receives_hr_citation(settings: Settings) -> None:
    script = ScriptedAnswers(answer="Some answer.", cited=lambda ids: ids[:2])
    with _client(settings, script) as client:
        response = client.post(
            "/ask", json={"question": "What is the salary range for Band C?"}, headers=_auth(EMPLOYEES_KEY)
        )
    assert response.status_code == 200
    for citation in response.json()["citations"]:
        assert not citation["source_filename"].startswith("hr_")
        assert not citation["source_filename"].startswith("finance_")


def test_provider_failure_is_generic_503_and_audited(settings: Settings) -> None:
    def responder(schema: type[BaseModel], prompt: str) -> BaseModel:
        raise RuntimeError("upstream secret-internal-detail")

    with _client(settings, responder) as client:
        response = client.post("/ask", json={"question": "annual leave"}, headers=_auth(HR_KEY))
    assert response.status_code == 503
    assert response.json() == {"detail": "Assistant temporarily unavailable"}
    assert "secret-internal-detail" not in response.text
    entry = _audit_entries(settings)[-1]
    assert entry["outcome"] == "error"
    assert entry["team"] == "hr"


def test_app_refuses_to_start_without_index(tmp_path: Path, settings: Settings) -> None:
    empty = settings.model_copy(update={"data_dir": tmp_path / "no-index-here"})
    app = create_app(settings=empty, adapter=HashingAdapter(chat_model=ScriptedChatModel(responder=ScriptedAnswers())))
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass


def test_injected_settings_and_audit_reach_rest_without_manual_overrides(settings: Settings) -> None:
    """Regression: `create_app(settings=..., audit=...)` must govern `POST /ask` auth and audit too.

    WHY: before the fix, REST read the global `.env` settings and the global audit log, so a caller
    that injected its own settings got the wrong keys and an audit line in the wrong file.
    """
    model = ScriptedChatModel(responder=ScriptedAnswers(evidence=[False]))
    app = create_app(
        settings=settings,
        adapter=HashingAdapter(chat_model=model),
        audit=AuditLogger(settings.log_dir, secrets=_ALL_KEYS),
    )
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What is the dress code?"}, headers=_auth(EMPLOYEES_KEY))
    assert response.status_code == 200
    assert response.json()["team"] == "employees"
    assert _audit_entries(settings)[-1]["team"] == "employees"
