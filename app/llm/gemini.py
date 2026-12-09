"""Gemini adapter built on `langchain-google-genai`.

Architectural boundary: the only module that imports Google Gemini classes.
All settings come from `Settings`, so no model ID is hardcoded here.
"""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.core.config import Settings
from app.llm.base import ModelProviderAdapter
from app.llm.retry import RetryingChatModel, RetryingEmbeddings


class GeminiAdapter(ModelProviderAdapter):
    """Provides Gemini chat and embedding models through LangChain.

    Args:
        settings: Loaded application settings with Gemini configuration.

    Raises:
        ValueError: If `GEMINI_API_KEY` or `GEMINI_LLM_MODEL` is not configured.
    """

    provider_name: str = "gemini"

    def __init__(self, settings: Settings) -> None:
        # WHY: whitespace-only values are treated as unset, so they fail here, not at the first API call.
        api_key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        llm_model = (settings.gemini_llm_model or "").strip()
        if not llm_model:
            raise ValueError("GEMINI_LLM_MODEL is not set")
        self.chat_model_name = llm_model
        self.embedding_model_name = settings.gemini_embedding_model
        self._api_key = api_key

    def get_chat_model(self) -> BaseChatModel:
        """Return a deterministic (temperature 0) Gemini chat model.

        Returns:
            A `BaseChatModel` that retries per-minute rate limits.
        """
        # WHY: max_retries=1 turns off the client's 1s/2s/4s retry. RetryingChatModel waits
        # for the server's "retry in Ns" hint, or for the per-minute window to pass.
        chat = ChatGoogleGenerativeAI(
            model=self.chat_model_name,
            api_key=self._api_key,
            temperature=0,
            max_retries=1,
        )
        return RetryingChatModel(inner=chat)

    def get_embeddings(self) -> Embeddings:
        """Return the Gemini embedding model.

        Returns:
            Embeddings that retry per-minute rate limits.
        """
        embeddings = GoogleGenerativeAIEmbeddings(model=self.embedding_model_name, api_key=self._api_key)
        return RetryingEmbeddings(embeddings)
