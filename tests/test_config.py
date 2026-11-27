"""Tests for team-scope mapping and API-key-to-team resolution.

Uses dummy key values only. Settings are built with `_env_file=None` so the
real `.env` is never read.
"""

import pytest

from app.core.config import Settings, configured_team_keys, get_allowed_doc_scopes, resolve_team_from_api_key


def _settings(**overrides: object) -> Settings:
    """Build settings without reading the real `.env` file.

    Args:
        **overrides: Field values to set explicitly.

    Returns:
        A `Settings` instance isolated from `.env`.
    """
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("team", "expected"),
    [
        ("hr", ["hr", "all"]),
        ("finance", ["finance", "all"]),
        ("employees", ["all"]),
    ],
)
def test_allowed_doc_scopes_per_team(team: str, expected: list[str]) -> None:
    """Each team sees its own scope plus `all`, and nothing else."""
    assert get_allowed_doc_scopes(team) == expected


def test_allowed_doc_scopes_fails_closed_for_unknown_team() -> None:
    """An unknown team raises instead of silently broadening access."""
    with pytest.raises(ValueError, match="Unknown team"):
        get_allowed_doc_scopes("general")


def test_resolve_team_maps_each_configured_key() -> None:
    """Each configured key resolves to its own team."""
    settings = _settings(
        hr_api_key="hr-test-value",
        finance_api_key="finance-test-value",
        employees_api_key="employees-test-value",
    )

    assert resolve_team_from_api_key(settings, "hr-test-value") == "hr"
    assert resolve_team_from_api_key(settings, "finance-test-value") == "finance"
    assert resolve_team_from_api_key(settings, "employees-test-value") == "employees"


@pytest.mark.parametrize("presented", [None, "", "   ", "wrong-test-value"])
def test_resolve_team_rejects_missing_empty_or_unknown_key(presented: str | None) -> None:
    """Missing, empty, whitespace-only, or unknown keys resolve to no team."""
    settings = _settings(hr_api_key="hr-test-value")

    assert resolve_team_from_api_key(settings, presented) is None


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_configured_key_is_disabled(blank: str) -> None:
    """An unset, empty, or whitespace-only team key is disabled and cannot match anything."""
    settings = _settings(hr_api_key=blank, finance_api_key=None, employees_api_key="employees-test-value")

    assert configured_team_keys(settings).keys() == {"employees"}
    assert resolve_team_from_api_key(settings, blank) is None


def test_surrounding_whitespace_in_env_values_is_ignored() -> None:
    """Stray spaces around a configured key or presented key do not break matching."""
    settings = _settings(hr_api_key="  hr-test-value  ")

    assert resolve_team_from_api_key(settings, "hr-test-value") == "hr"
    assert resolve_team_from_api_key(settings, " hr-test-value ") == "hr"
