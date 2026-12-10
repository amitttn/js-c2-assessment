"""Tests for the structured audit logger and query sanitization.

Writes only to pytest's `tmp_path`. No network calls.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pydantic import SecretStr

import app.core.audit as audit_module
from app.core.audit import MAX_QUERY_CHARS, AuditLogger, redact_secrets, sanitize_query
from app.core.config import Settings

REQUIRED_FIELDS = {"timestamp", "interface", "team", "tool", "query", "outcome", "citations"}


@pytest.fixture
def logger(tmp_path: Path) -> AuditLogger:
    """Audit logger writing into a temporary `logs/` directory."""
    return AuditLogger(tmp_path / "logs")


def test_record_appends_one_json_line_with_required_fields(logger: AuditLogger) -> None:
    """Each call writes exactly one parseable line containing every required field."""
    logger.record(
        interface="rest",
        team="hr",
        tool="POST /ask",
        query="How many annual leave days?",
        outcome="success",
        citations=["hr-leave-policy-v2::annual-leave"],
    )
    logger.record(interface="mcp", team="general", tool="list_sources", query="", outcome="success")

    lines = logger.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(first) == REQUIRED_FIELDS
    assert first["citations"] == ["hr-leave-policy-v2::annual-leave"]
    assert logger.path == logger.path.parent / "audit.jsonl"


def test_timestamp_is_utc_iso8601(logger: AuditLogger) -> None:
    """Timestamps are ISO-8601 and carry a zero UTC offset."""
    entry = logger.record(interface="rest", team="hr", tool="POST /ask", query="q", outcome="success")

    parsed = datetime.fromisoformat(entry["timestamp"])
    assert parsed.utcoffset() == timedelta(0)


def test_log_directory_is_created(tmp_path: Path) -> None:
    """A missing log directory is created on construction."""
    target = tmp_path / "nested" / "logs"
    AuditLogger(target)

    assert target.is_dir()


@pytest.mark.parametrize(
    ("field", "value"),
    [("interface", "smtp"), ("team", "interns"), ("outcome", "maybe")],
)
def test_unknown_interface_team_or_outcome_is_rejected(logger: AuditLogger, field: str, value: str) -> None:
    """Unrecognized values fail loudly instead of writing a misleading entry."""
    kwargs = {"interface": "rest", "team": "hr", "tool": "POST /ask", "query": "q", "outcome": "success"}
    kwargs[field] = value

    with pytest.raises(ValueError):
        logger.record(**kwargs)  # type: ignore[arg-type]

    assert not logger.path.exists()


def test_record_sanitizes_query_to_a_single_line(logger: AuditLogger) -> None:
    """A query with newlines cannot forge extra audit lines."""
    logger.record(interface="rest", team="hr", tool="POST /ask", query="line one\nline two", outcome="success")

    lines = logger.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["query"] == "line one line two"


def test_concurrent_writes_do_not_interleave(logger: AuditLogger) -> None:
    """Parallel writers produce one intact JSON object per call."""
    def write(i: int) -> None:
        logger.record(interface="rest", team="hr", tool="POST /ask", query=f"q{i}", outcome="success")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(50)))

    lines = logger.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50
    assert all(json.loads(line)["team"] == "hr" for line in lines)


def test_entries_are_also_written_to_stdout(logger: AuditLogger, capsys: pytest.CaptureFixture[str]) -> None:
    """Audit lines also reach stdout for container logs."""
    logger.record(interface="rest", team="finance", tool="POST /ask", query="q", outcome="success")

    printed = capsys.readouterr().out.strip()
    assert json.loads(printed)["team"] == "finance"


def test_sanitize_query_flattens_control_characters_and_whitespace() -> None:
    """Tabs, newlines, and other control characters become single spaces."""
    assert sanitize_query("  hello\n\nworld\x07\tagain  ") == "hello world again"


def test_sanitize_query_truncates_to_limit() -> None:
    """Long queries are cut to MAX_QUERY_CHARS with no trailing space."""
    result = sanitize_query("ab " * 300)

    assert len(result) <= MAX_QUERY_CHARS
    assert not result.endswith(" ")


def test_record_redacts_pasted_api_key_from_query(tmp_path: Path) -> None:
    """A key pasted into a question never reaches the audit file or stdout."""
    logger = AuditLogger(tmp_path / "logs", secrets=["hr-test-value"])
    logger.record(
        interface="rest",
        team="hr",
        tool="POST /ask",
        query="my key is hr-test-value, what is leave?",
        outcome="success",
    )

    text = logger.path.read_text(encoding="utf-8")
    assert "hr-test-value" not in text
    assert "[REDACTED]" in text


def test_default_audit_logger_redacts_gemini_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The process-wide logger redacts a bare Gemini key, not only team keys and Bearer tokens."""
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("gemini-test-value"),
        hr_api_key=SecretStr("hr-test-value"),
        log_dir=tmp_path / "logs",
    )
    monkeypatch.setattr(audit_module, "get_settings", lambda: settings)
    audit_module.get_audit_logger.cache_clear()
    try:
        logger = audit_module.get_audit_logger()
        logger.record(
            interface="rest",
            team="hr",
            tool="POST /ask",
            query="is gemini-test-value or hr-test-value valid?",
            outcome="success",
        )
    finally:
        audit_module.get_audit_logger.cache_clear()

    text = (tmp_path / "logs" / "audit.jsonl").read_text(encoding="utf-8")
    assert "gemini-test-value" not in text
    assert "hr-test-value" not in text
    assert "[REDACTED]" in text


def test_redact_secrets_removes_bearer_tokens_and_ignores_empty_secrets() -> None:
    """Any `Bearer <token>` pair is redacted, and an empty secret never blanks the text."""
    result = redact_secrets("use Bearer abc123 now", secrets=["", "   "])

    assert "abc123" not in result
    assert result == "use Bearer [REDACTED] now"


def test_redact_secrets_handles_overlapping_secrets() -> None:
    """A long key containing a shorter key is fully removed (longest match first)."""
    result = redact_secrets("value=key-long-secret", secrets=["key", "key-long-secret"])

    assert "secret" not in result
    assert "key" not in result
