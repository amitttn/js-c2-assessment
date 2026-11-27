"""Application settings (loaded from .env / environment) and team access mapping.

Architectural boundary: configuration only. Secrets are read from the environment,
never hardcoded. Team identity is resolved here and consumed by auth in Phase 2.
"""

import hmac
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants import SCOPE_ALL, TEAM_EMPLOYEES, TEAM_FINANCE, TEAM_HR


class Settings(BaseSettings):
    """Typed application settings sourced from environment variables and `.env`.

    Attributes:
        llm_provider: Name of the LLM adapter to use (see `app/llm/factory.py`).
        gemini_api_key: Gemini API key. Secret; never logged.
        gemini_llm_model: Gemini chat model ID. Read from env, never hardcoded.
        gemini_embedding_model: Gemini embedding model ID.
        hr_api_key: API key that maps to team `hr`.
        finance_api_key: API key that maps to team `finance`.
        employees_api_key: API key that maps to team `employees`.
        data_dir: Directory for the FAISS index and SQLite database.
        docs_dir: Directory containing the Markdown knowledge base.
        log_dir: Directory for the audit log.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_llm_model: str | None = None
    gemini_embedding_model: str = "gemini-embedding-001"

    hr_api_key: SecretStr | None = None
    finance_api_key: SecretStr | None = None
    employees_api_key: SecretStr | None = None

    data_dir: Path = Path("./data")
    docs_dir: Path = Path("./docs")
    log_dir: Path = Path("./logs")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Returns:
        The cached `Settings` instance loaded from the environment and `.env`.
    """
    return Settings()


def configured_team_keys(settings: Settings) -> dict[str, SecretStr]:
    """Return the configured API key for each team, skipping empty entries.

    WHY: an unset or empty key must never match a presented empty credential,
    so disabled teams are simply absent from the mapping.

    Args:
        settings: Loaded application settings.

    Returns:
        A mapping of team identifier to its secret API key.
    """
    candidates: dict[str, SecretStr | None] = {
        TEAM_HR: settings.hr_api_key,
        TEAM_FINANCE: settings.finance_api_key,
        TEAM_EMPLOYEES: settings.employees_api_key,
    }
    return {
        team: secret
        for team, secret in candidates.items()
        if secret is not None and secret.get_secret_value().strip()
    }


def resolve_team_from_api_key(settings: Settings, presented_key: str | None) -> str | None:
    """Resolve the team for a presented API key using constant-time comparison.

    WHY: `hmac.compare_digest` avoids leaking key prefixes through response timing.

    Args:
        settings: Loaded application settings.
        presented_key: The raw key from the `Authorization` header, or None.

    Returns:
        The matching team identifier, or None if the key is missing or unknown.
    """
    candidate = (presented_key or "").strip()
    if not candidate:
        return None
    matched: str | None = None
    for team, secret in configured_team_keys(settings).items():
        if hmac.compare_digest(candidate.encode(), secret.get_secret_value().strip().encode()):
            matched = team
    return matched


def get_allowed_doc_scopes(team: str) -> list[str]:
    """Return the document access scopes a team may read.

    Args:
        team: Team identifier (`hr`, `finance`, or `employees`).

    Returns:
        The list of `access_scope` values visible to the team.

    Raises:
        ValueError: If the team is unknown. Failing closed prevents accidental broadening.
    """
    scopes: dict[str, list[str]] = {
        TEAM_HR: [TEAM_HR, SCOPE_ALL],
        TEAM_FINANCE: [TEAM_FINANCE, SCOPE_ALL],
        TEAM_EMPLOYEES: [SCOPE_ALL],
    }
    if team not in scopes:
        raise ValueError(f"Unknown team '{team}'")
    return list(scopes[team])
