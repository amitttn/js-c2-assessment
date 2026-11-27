"""Tests for Bearer authentication, AuthContext immutability, and the REST auth dependency.

Uses dummy key values and a throwaway FastAPI app, so no real `.env` is read and
no network calls are made. Audit output is written to pytest's `tmp_path`.
"""

import dataclasses
import json
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.core.audit import AuditLogger, get_audit_logger
from app.core.auth import AuthContext, get_auth_context, resolve_auth_context
from app.core.config import Settings, get_settings

HR_KEY = "hr-test-value"
FINANCE_KEY = "finance-test-value"
EMPLOYEES_KEY = "employees-test-value"


def _settings(**overrides: object) -> Settings:
    """Build settings without reading the real `.env` file.

    Args:
        **overrides: Field values to set explicitly.

    Returns:
        A `Settings` instance isolated from `.env`.
    """
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


@pytest.fixture
def settings() -> Settings:
    """Settings with one dummy key per team."""
    return _settings(hr_api_key=HR_KEY, finance_api_key=FINANCE_KEY, employees_api_key=EMPLOYEES_KEY)


@pytest.fixture
def audit(tmp_path: Path) -> AuditLogger:
    """Audit logger writing into a temporary directory."""
    return AuditLogger(tmp_path / "logs")


def _client(settings: Settings, audit: AuditLogger) -> TestClient:
    """Build a throwaway app whose only route is protected by `get_auth_context`.

    Args:
        settings: Settings injected via dependency override.
        audit: Audit logger injected via dependency override.

    Returns:
        A `TestClient` for the throwaway app.
    """
    app = FastAPI()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_audit_logger] = lambda: audit

    @app.post("/ask")
    def ask(auth: AuthContext = Depends(get_auth_context)) -> dict[str, str]:
        return {"team": auth.team, "key_label": auth.key_label}

    return TestClient(app)


def _read_entries(path: Path) -> list[dict[str, object]]:
    """Parse every JSON line in an audit file, or return [] if none exists yet."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(("team", "key"), [("hr", HR_KEY), ("finance", FINANCE_KEY), ("employees", EMPLOYEES_KEY)])
def test_resolve_returns_team_and_safe_label(settings: Settings, team: str, key: str) -> None:
    """Each key resolves to its team, and the label never contains the raw key."""
    auth = resolve_auth_context(f"Bearer {key}", settings)

    assert auth == AuthContext(team=team, key_label=f"{team}_key")
    assert key not in auth.key_label


def test_auth_context_is_immutable(settings: Settings) -> None:
    """AuthContext cannot be changed after it is created."""
    auth = resolve_auth_context(f"Bearer {HR_KEY}", settings)

    with pytest.raises(dataclasses.FrozenInstanceError):
        auth.team = "finance"  # type: ignore[misc]


def test_bearer_scheme_is_case_insensitive_and_whitespace_tolerant(settings: Settings) -> None:
    """RFC 7235 scheme matching: `bearer` in any case, with extra spaces, is accepted."""
    assert resolve_auth_context(f"bearer   {HR_KEY}", settings).team == "hr"


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        f"Basic {HR_KEY}",
        f"Token {HR_KEY}",
        f"Bearer {HR_KEY} extra",
        HR_KEY,
        "Bearer wrong-test-value",
    ],
)
def test_missing_malformed_or_unknown_credentials_are_401(settings: Settings, header: str | None) -> None:
    """Every missing, malformed, or unrecognized credential raises a generic 401."""
    with pytest.raises(HTTPException) as exc_info:
        resolve_auth_context(header, settings)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Unauthorized"


def test_no_configured_keys_rejects_every_credential() -> None:
    """With no team keys configured, every presented key is rejected."""
    with pytest.raises(HTTPException) as exc_info:
        resolve_auth_context(f"Bearer {HR_KEY}", _settings())

    assert exc_info.value.status_code == 401


def test_valid_key_reaches_handler(settings: Settings, audit: AuditLogger) -> None:
    """A valid key authenticates and the handler sees the matching team."""
    response = _client(settings, audit).post("/ask", headers={"Authorization": f"Bearer {FINANCE_KEY}"})

    assert response.status_code == 200
    assert response.json() == {"team": "finance", "key_label": "finance_key"}


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong-test-value"}, {"Authorization": f"Basic {HR_KEY}"}],
)
def test_missing_or_invalid_key_returns_401_and_is_audited(
    settings: Settings, audit: AuditLogger, headers: dict[str, str]
) -> None:
    """A 401 has a generic body and the Bearer challenge header, and is audited as anonymous."""
    response = _client(settings, audit).post("/ask", headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}
    assert response.headers["WWW-Authenticate"] == "Bearer"

    entry = _read_entries(audit.path)[-1]
    assert entry["team"] == "anonymous"
    assert entry["outcome"] == "unauthorized"
    assert entry["interface"] == "rest"
    assert entry["tool"] == "POST /ask"
    assert entry["query"] == ""


def test_audit_log_never_contains_raw_keys(settings: Settings, audit: AuditLogger) -> None:
    """Neither the valid nor the rejected key is written to the audit file."""
    client = _client(settings, audit)
    client.post("/ask", headers={"Authorization": f"Bearer {HR_KEY}"})
    client.post("/ask", headers={"Authorization": "Bearer wrong-test-value"})

    text = audit.path.read_text(encoding="utf-8") if audit.path.exists() else ""
    assert HR_KEY not in text
    assert "wrong-test-value" not in text


def test_team_is_resolved_per_request_not_cached(settings: Settings, audit: AuditLogger) -> None:
    """Alternating keys give each request its own team, with no leakage between calls."""
    client = _client(settings, audit)
    teams = [
        client.post("/ask", headers={"Authorization": f"Bearer {key}"}).json()["team"]
        for key in (HR_KEY, FINANCE_KEY, HR_KEY, EMPLOYEES_KEY)
    ]

    assert teams == ["hr", "finance", "hr", "employees"]
