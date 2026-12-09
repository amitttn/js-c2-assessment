"""Tests for the LLM adapter contract, factory selection, and Gemini wiring.

Uses only fake models and a dummy key, so no network calls are made.
"""

import pytest
from langchain_core.embeddings import Embeddings, FakeEmbeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.core.config import Settings
from app.llm import factory
from app.llm.base import ModelProviderAdapter
from app.llm.factory import create_model_adapter
from app.llm.gemini import GeminiAdapter
from app.llm.retry import (
    RetryingChatModel,
    RetryingEmbeddings,
    call_with_rate_limit_retry,
    is_retryable_rate_limit,
    rate_limit_delay_seconds,
)


def _settings(**overrides: object) -> Settings:
    """Build settings without reading the real `.env` file.

    Args:
        **overrides: Field values to set explicitly.

    Returns:
        A `Settings` instance isolated from `.env`.
    """
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


class FakeAdapter(ModelProviderAdapter):
    """In-memory adapter used to prove providers can be swapped via the factory."""

    provider_name = "fake"

    def __init__(self, settings: Settings) -> None:
        self.chat_model_name = "fake-chat"
        self.embedding_model_name = "fake-embed"

    def get_chat_model(self) -> BaseChatModel:
        return FakeListChatModel(responses=["fake answer"])

    def get_embeddings(self) -> Embeddings:
        return FakeEmbeddings(size=4)


def test_factory_returns_registered_fake_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new provider registered in the factory is selected by LLM_PROVIDER alone."""
    monkeypatch.setitem(factory._PROVIDERS, "fake", FakeAdapter)

    adapter = create_model_adapter(_settings(llm_provider="fake"))

    assert isinstance(adapter, FakeAdapter)
    assert adapter.get_chat_model().invoke("hi").content == "fake answer"
    assert len(adapter.get_embeddings().embed_query("hi")) == 4


def test_factory_rejects_unknown_provider() -> None:
    """An unregistered provider fails with a clear ValueError."""
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER 'nope'"):
        create_model_adapter(_settings(llm_provider="nope"))


def test_factory_defaults_to_gemini_provider() -> None:
    """The default provider is Gemini when LLM_PROVIDER is not set."""
    settings = _settings(gemini_api_key="dummy-test-value", gemini_llm_model="test-chat-model")

    adapter = create_model_adapter(settings)

    assert isinstance(adapter, GeminiAdapter)
    assert adapter.provider_name == "gemini"


def test_gemini_adapter_returns_langchain_abstractions() -> None:
    """GeminiAdapter exposes LangChain chat and embedding objects without network calls."""
    adapter = GeminiAdapter(_settings(gemini_api_key="dummy-test-value", gemini_llm_model="test-chat-model"))

    assert isinstance(adapter.get_chat_model(), BaseChatModel)
    assert isinstance(adapter.get_embeddings(), Embeddings)
    assert adapter.chat_model_name == "test-chat-model"
    assert adapter.embedding_model_name == "gemini-embedding-001"


def test_gemini_adapter_requires_api_key() -> None:
    """Missing GEMINI_API_KEY fails fast at construction."""
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiAdapter(_settings(gemini_llm_model="test-chat-model"))


def test_gemini_adapter_requires_chat_model() -> None:
    """Missing GEMINI_LLM_MODEL fails fast; no model ID is hardcoded in code."""
    with pytest.raises(ValueError, match="GEMINI_LLM_MODEL"):
        GeminiAdapter(_settings(gemini_api_key="dummy-test-value"))


@pytest.mark.parametrize("blank", ["", "   "])
def test_gemini_adapter_treats_blank_api_key_as_unset(blank: str) -> None:
    """A blank or whitespace-only GEMINI_API_KEY fails at construction, not at the first call."""
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiAdapter(_settings(gemini_api_key=blank, gemini_llm_model="test-chat-model"))


class _RateLimited(Exception):
    """Stand-in for a Gemini 429. Carries a status code the retry policy recognizes."""

    def __init__(self, message: str = "429 RESOURCE_EXHAUSTED") -> None:
        super().__init__(message)
        self.code = 429
        self.status = "RESOURCE_EXHAUSTED"


class _FlakyChat(BaseChatModel):
    """Fails with a 429 a fixed number of times, then returns a reply."""

    failures_left: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.failures_left > 0:
            self.failures_left -= 1
            raise _RateLimited("429 RESOURCE_EXHAUSTED. Please retry in 12s.")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


class _FlakyEmbeddings(Embeddings):
    """Fails the first query with a 429, then embeds."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        if self.calls == 1:
            raise _RateLimited()
        return [1.0]


def test_rate_limit_uses_server_retry_hint() -> None:
    """A 'retry in Ns' message sets the wait, plus one second of cushion."""
    delay = rate_limit_delay_seconds(_RateLimited("Please retry in 12.5s."), failed_attempt=1)

    assert delay == 13.5


def test_rate_limit_without_hint_waits_out_the_minute() -> None:
    """With no hint the wait grows from 20s to 60s so a per-minute window can expire."""
    error = _RateLimited("429 RESOURCE_EXHAUSTED")

    assert rate_limit_delay_seconds(error, 1) == 20.0
    assert rate_limit_delay_seconds(error, 2) == 40.0
    assert rate_limit_delay_seconds(error, 3) == 60.0


def test_daily_quota_is_not_retried() -> None:
    """A daily cap will not clear in a minute, so it fails immediately."""
    error = _RateLimited("429 RESOURCE_EXHAUSTED. Quota exceeded per day.")

    assert is_retryable_rate_limit(error) is False


def test_call_retries_rate_limit_then_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 429 is retried. The sleep is recorded and the successful value is returned."""
    waits: list[float] = []
    calls = {"n": 0}

    def operation() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _RateLimited()
        return "done"

    result = call_with_rate_limit_retry(operation, sleep=waits.append)

    assert result == "done"
    assert calls["n"] == 3
    assert waits == [20.0, 40.0]


def test_call_does_not_retry_other_errors() -> None:
    """A non-rate-limit error is raised on the first attempt."""
    calls = {"n": 0}

    def operation() -> None:
        calls["n"] += 1
        raise RuntimeError("quota exhausted (simulated, non-transient)")

    with pytest.raises(RuntimeError, match="non-transient"):
        call_with_rate_limit_retry(operation, sleep=lambda _seconds: None)

    assert calls["n"] == 1


def test_retrying_chat_model_survives_a_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct chat call retries a 429 inside `_generate`."""
    monkeypatch.setattr("app.llm.retry.time.sleep", lambda _seconds: None)
    model = RetryingChatModel(inner=_FlakyChat(failures_left=2))

    result = model.invoke([HumanMessage(content="hello")])

    assert result.content == "ok"


def test_structured_output_retries_the_provider_runnable(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent calls `with_structured_output(...).invoke`, so that path must retry too."""
    monkeypatch.setattr("app.llm.retry.time.sleep", lambda _seconds: None)

    class _Schema:
        pass

    class _Once:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, prompt: object, config: object | None = None, **kwargs: object) -> str:
            self.calls += 1
            if self.calls == 1:
                raise _RateLimited("429 RESOURCE_EXHAUSTED. Please retry in 5s.")
            return "parsed"

    runnable = _Once()

    class _StructuredChat(_FlakyChat):
        def with_structured_output(self, schema: object, *args: object, **kwargs: object) -> _Once:
            return runnable

    model = RetryingChatModel(inner=_StructuredChat())

    assert model.with_structured_output(_Schema).invoke("question") == "parsed"
    assert runnable.calls == 2


def test_retrying_embeddings_retries_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Search embeddings retry a 429 instead of failing the request."""
    monkeypatch.setattr("app.llm.retry.time.sleep", lambda _seconds: None)
    embeddings = RetryingEmbeddings(_FlakyEmbeddings())

    assert embeddings.embed_query("annual leave") == [1.0]


def test_gemini_adapter_wraps_models_with_rate_limit_retry() -> None:
    """The Gemini adapter returns the retrying wrappers and disables the short client retry."""
    adapter = GeminiAdapter(_settings(gemini_api_key="dummy-test-value", gemini_llm_model="test-chat-model"))

    chat = adapter.get_chat_model()
    embeddings = adapter.get_embeddings()

    assert isinstance(chat, RetryingChatModel)
    assert chat.inner.max_retries == 1
    assert isinstance(embeddings, RetryingEmbeddings)


@pytest.mark.parametrize("blank", ["", "   "])
def test_gemini_adapter_treats_blank_chat_model_as_unset(blank: str) -> None:
    """A blank or whitespace-only GEMINI_LLM_MODEL fails at construction."""
    with pytest.raises(ValueError, match="GEMINI_LLM_MODEL"):
        GeminiAdapter(_settings(gemini_api_key="dummy-test-value", gemini_llm_model=blank))
