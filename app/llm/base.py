"""Abstract LLM provider adapter.

Architectural boundary: the single seam between provider SDKs and the rest of the app.
Callers receive LangChain `BaseChatModel` and `Embeddings` objects only, so LangGraph,
retrieval, and ingestion never import provider-specific classes.
"""

from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel


class ModelProviderAdapter(ABC):
    """Contract every LLM provider adapter must implement.

    Attributes:
        provider_name: Short provider identifier, e.g. `"gemini"`.
        chat_model_name: Model ID used for chat completions.
        embedding_model_name: Model ID used for embeddings.
    """

    provider_name: str
    chat_model_name: str
    embedding_model_name: str

    @abstractmethod
    def get_chat_model(self) -> BaseChatModel:
        """Return a LangChain chat model for this provider.

        Returns:
            A configured `BaseChatModel` instance.
        """

    @abstractmethod
    def get_embeddings(self) -> Embeddings:
        """Return a LangChain embeddings model for this provider.

        Returns:
            A configured `Embeddings` instance.
        """
