"""Tests for the LLM adapter contract, factory selection, and Gemini wiring.

Uses only fake models and a dummy key, so no network calls are made.
"""

import pytest
from langchain_core.embeddings import Embeddings, FakeEmbeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.core.config import Settings
from app.llm import factory
from app.llm.base import ModelProviderAdapter
from app.llm.factory import create_model_adapter
from app.llm.gemini import GeminiAdapter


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


@pytest.mark.parametrize("blank", ["", "   "])
def test_gemini_adapter_treats_blank_chat_model_as_unset(blank: str) -> None:
    """A blank or whitespace-only GEMINI_LLM_MODEL fails at construction."""
    with pytest.raises(ValueError, match="GEMINI_LLM_MODEL"):
        GeminiAdapter(_settings(gemini_api_key="dummy-test-value", gemini_llm_model=blank))
