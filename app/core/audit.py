"""Structured JSON Lines audit logger.

Architectural boundary: the only writer of `logs/audit.jsonl`. Callers pass safe
fields only (no API keys, no document body text). Queries are sanitized inside
`AuditLogger.record`, so no caller can skip that step.
"""

import json
import logging
import re
import sys
import threading
import unicodedata
from collections.abc import Iterable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import configured_team_keys, get_settings
from app.core.constants import (
    INTERFACE_MCP,
    INTERFACE_REST,
    OUTCOME_ERROR,
    OUTCOME_NOT_FOUND,
    OUTCOME_SUCCESS,
    OUTCOME_UNAUTHORIZED,
    TEAM_ANONYMOUS,
    TEAM_GENERAL,
    TEAM_FINANCE,
    TEAM_HR,
)

AUDIT_FILENAME = "audit.jsonl"
MAX_QUERY_CHARS = 200

VALID_INTERFACES = frozenset({INTERFACE_REST, INTERFACE_MCP})
VALID_OUTCOMES = frozenset({OUTCOME_SUCCESS, OUTCOME_NOT_FOUND, OUTCOME_UNAUTHORIZED, OUTCOME_ERROR})
VALID_TEAMS = frozenset({TEAM_HR, TEAM_FINANCE, TEAM_GENERAL, TEAM_ANONYMOUS})

_logger = logging.getLogger("secure_kb.audit")
_BEARER_TOKEN_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_REDACTED = "[REDACTED]"


class _StdoutHandler(logging.Handler):
    """Writes audit lines to whatever `sys.stdout` is at emit time.

    WHY: resolving stdout per call keeps the handler valid when the stream is
    swapped (for example by pytest capture) after the logger was configured.
    """

    def emit(self, record: logging.LogRecord) -> None:
        sys.stdout.write(self.format(record) + "\n")
        sys.stdout.flush()


def _ensure_stdout_handler() -> None:
    """Attach the stdout handler once, so audit lines also appear in container logs."""
    if _logger.handlers:
        return
    handler = _StdoutHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def sanitize_query(text: str, max_chars: int = MAX_QUERY_CHARS) -> str:
    """Make a query safe for a single-line audit entry.

    Control characters (including newlines and tabs) become spaces, runs of
    whitespace collapse to one space, and the result is truncated.

    Args:
        text: Raw query text from the caller.
        max_chars: Maximum length of the returned string.

    Returns:
        A single-line string of at most `max_chars` characters.
    """
    printable = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in text)
    collapsed = " ".join(printable.split())
    return collapsed[:max_chars].rstrip()


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace configured API keys and any `Bearer <token>` pair in free text.

    WHY: users sometimes paste their key into a question. The key must never reach
    `audit.jsonl`, even though the question itself is logged.

    Args:
        text: Raw query text.
        secrets: Raw API key values to remove. Empty values are ignored.

    Returns:
        The text with every secret and bearer token replaced by `[REDACTED]`.
    """
    redacted = _BEARER_TOKEN_RE.sub(f"Bearer {_REDACTED}", text)
    # WHY: longest first, so a key that contains a shorter key is fully removed.
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        redacted = redacted.replace(secret, _REDACTED)
    return redacted


class AuditLogger:
    """Appends one JSON object per line to `<log_dir>/audit.jsonl` and to stdout.

    Args:
        log_dir: Directory for the audit file. Created if it does not exist.
        secrets: Raw API key values to redact from every logged query.
    """

    def __init__(self, log_dir: Path, secrets: Iterable[str] = ()) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self._path = log_dir / AUDIT_FILENAME
        self._secrets = tuple(s for s in secrets if s)
        # WHY: the lock keeps lines from interleaving when threads log at the same time.
        self._lock = threading.Lock()
        _ensure_stdout_handler()

    @property
    def path(self) -> Path:
        """Path of the JSON Lines audit file."""
        return self._path

    def record(
        self,
        *,
        interface: str,
        team: str,
        tool: str,
        query: str,
        outcome: str,
        citations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Write one audit entry.

        Args:
            interface: `rest` or `mcp`.
            team: `hr`, `finance`, `general`, or `anonymous`.
            tool: Endpoint or tool name, e.g. `POST /ask` or `search_knowledge`.
            query: Raw query or section ID. Sanitized before it is written.
            outcome: `success`, `not_found`, `unauthorized`, or `error`.
            citations: Section IDs cited in the answer. IDs only, never body text.

        Returns:
            The entry that was written.

        Raises:
            ValueError: If `interface`, `team`, or `outcome` is not recognized.
        """
        if interface not in VALID_INTERFACES:
            raise ValueError(f"Unknown audit interface '{interface}'")
        if team not in VALID_TEAMS:
            raise ValueError(f"Unknown audit team '{team}'")
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"Unknown audit outcome '{outcome}'")

        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "interface": interface,
            "team": team,
            "tool": tool,
            "query": sanitize_query(redact_secrets(query, self._secrets)),
            "outcome": outcome,
            "citations": list(citations or []),
        }
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        _logger.info(line)
        return entry


@lru_cache(maxsize=1)
def get_audit_logger() -> AuditLogger:
    """Return the process-wide audit logger for the configured `LOG_DIR`.

    Returns:
        The cached `AuditLogger` instance.
    """
    settings = get_settings()
    secrets = [secret.get_secret_value() for secret in configured_team_keys(settings).values()]
    # WHY: also redact the provider key, so a bare Gemini key pasted into a question
    # (without a "Bearer" prefix the regex would catch) never reaches the audit file.
    if settings.gemini_api_key is not None and settings.gemini_api_key.get_secret_value().strip():
        secrets.append(settings.gemini_api_key.get_secret_value())
    return AuditLogger(settings.log_dir, secrets=secrets)
