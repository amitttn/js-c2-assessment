"""Shared pytest fixtures.

WHY: tests must be hermetic. Clearing the app's env vars stops a developer's shell
or real `.env` values from changing test outcomes or leaking into test output.
"""

from pathlib import Path

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.services.ingestion import run_ingestion
from scripts.evaluate import QUESTION_BANK_PATH, QuestionBank, parse_question_bank
from tests.fakes import HashingAdapter

_APP_ENV_VARS = (
    "LLM_PROVIDER",
    "GEMINI_API_KEY",
    "GEMINI_LLM_MODEL",
    "GEMINI_EMBEDDING_MODEL",
    "HR_API_KEY",
    "FINANCE_API_KEY",
    "EMPLOYEES_API_KEY",
)

_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture(autouse=True)
def _isolate_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove app-specific environment variables before every test.

    Args:
        monkeypatch: Pytest fixture used to unset variables for the test duration.
    """
    for name in _APP_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def bank() -> QuestionBank:
    """The parsed answer key (`test_questions_all.md`). Read only, never indexed."""
    return parse_question_bank(QUESTION_BANK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def eval_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Settings with dummy keys, a hashing-embedding index built from `docs/`, and a temp log dir."""
    base = tmp_path_factory.mktemp("evaluate")
    data = base / "data"
    run_ingestion(docs_dir=_DOCS_DIR, data_dir=data, adapter=HashingAdapter())
    return Settings(
        _env_file=None,
        hr_api_key=SecretStr("hr-test-key-0001"),
        finance_api_key=SecretStr("finance-test-key-0002"),
        employees_api_key=SecretStr("employees-test-key-0003"),
        data_dir=data,
        docs_dir=_DOCS_DIR,
        log_dir=base / "logs",
    )
