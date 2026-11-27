"""Shared pytest fixtures.

WHY: tests must be hermetic. Clearing the app's env vars stops a developer's shell
or real `.env` values from changing test outcomes or leaking into test output.
"""

import pytest

_APP_ENV_VARS = (
    "LLM_PROVIDER",
    "GEMINI_API_KEY",
    "GEMINI_LLM_MODEL",
    "GEMINI_EMBEDDING_MODEL",
    "HR_API_KEY",
    "FINANCE_API_KEY",
    "EMPLOYEES_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolate_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove app-specific environment variables before every test.

    Args:
        monkeypatch: Pytest fixture used to unset variables for the test duration.
    """
    for name in _APP_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
