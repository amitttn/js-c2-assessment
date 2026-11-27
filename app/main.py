"""FastAPI application assembly: lifespan (index + agent) and router mounting.

Architectural boundary: wiring only. The index and compiled graph are built once at startup
and stored on `app.state`. Nothing request-specific is stored there. `/mcp` is mounted in Phase 6.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent.graph import build_agent_graph
from app.core.config import Settings, get_settings
from app.interfaces.rest import router as rest_router
from app.llm.base import ModelProviderAdapter
from app.llm.factory import create_model_adapter
from app.services.retrieval import KnowledgeIndex


def create_app(settings: Settings | None = None, adapter: ModelProviderAdapter | None = None) -> FastAPI:
    """Build the FastAPI app. Settings and the adapter are resolved at startup, not import.

    WHY: importing `app.main` must not require a Gemini key or an index, so tests and
    `uvicorn` can both load the module safely.

    Args:
        settings: Optional settings override (tests). Defaults to `get_settings()`.
        adapter: Optional adapter override (tests). Defaults to `create_model_adapter(settings)`.

    Returns:
        The configured FastAPI application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        model_adapter = adapter or create_model_adapter(cfg)
        # WHY: a missing or mismatched index stops startup, so the API never answers from a broken index.
        index = KnowledgeIndex.load(cfg.data_dir, model_adapter)
        app.state.agent = build_agent_graph(index, model_adapter.get_chat_model())
        yield

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan)
    app.include_router(rest_router)
    return app


app = create_app()
