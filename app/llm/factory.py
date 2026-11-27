"""Adapter factory: selects the LLM provider from configuration.

Architectural boundary: the only place that maps `LLM_PROVIDER` to an adapter class.
Adding a provider means implementing `ModelProviderAdapter` and registering it here.
"""

from app.core.config import Settings
from app.llm.base import ModelProviderAdapter
from app.llm.gemini import GeminiAdapter

_PROVIDERS: dict[str, type[ModelProviderAdapter]] = {
    GeminiAdapter.provider_name: GeminiAdapter,
}


def create_model_adapter(settings: Settings) -> ModelProviderAdapter:
    """Instantiate the adapter named by `settings.llm_provider`.

    Args:
        settings: Loaded application settings.

    Returns:
        A ready-to-use `ModelProviderAdapter` instance.

    Raises:
        ValueError: If the configured provider is not registered.
    """
    provider = (settings.llm_provider or GeminiAdapter.provider_name).strip().lower()
    adapter_cls = _PROVIDERS.get(provider)
    if adapter_cls is None:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Supported: {sorted(_PROVIDERS)}")
    return adapter_cls(settings)
