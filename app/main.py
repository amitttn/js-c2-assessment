"""FastAPI application assembly: lifespan (index + agent + MCP) and router mounting.

Architectural boundary: wiring only. The index and compiled graph are built once at startup
and stored on `app.state`. Nothing request-specific is stored there. `/mcp` is a single exact
route, guarded by Bearer auth, so the reachable URL is `/mcp` and never `/mcp/mcp`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent.graph import build_agent_graph
from app.core.audit import AuditLogger, get_audit_logger
from app.core.config import Settings, get_settings
from app.interfaces.mcp_server import MCP_PATH, BearerAuthGuard, create_mcp_server
from app.interfaces.rest import router as rest_router
from app.llm.base import ModelProviderAdapter
from app.llm.factory import create_model_adapter
from app.services.retrieval import KnowledgeIndex


def create_app(
    settings: Settings | None = None,
    adapter: ModelProviderAdapter | None = None,
    audit: AuditLogger | None = None,
) -> FastAPI:
    """Build the FastAPI app. Settings and the adapter are resolved at startup, not import.

    WHY: importing `app.main` must not require a Gemini key or an index, so tests and
    `uvicorn` can both load the module safely.

    Args:
        settings: Optional settings override (tests). Defaults to `get_settings()`.
        adapter: Optional adapter override (tests). Defaults to `create_model_adapter(settings)`.
        audit: Optional audit logger override (tests). Defaults to `get_audit_logger()`.

    Returns:
        The configured FastAPI application.
    """
    resolve_settings: Callable[[], Settings] = (lambda: settings) if settings is not None else get_settings
    resolve_audit: Callable[[], AuditLogger] = (lambda: audit) if audit is not None else get_audit_logger

    # WHY: the MCP server is built now, but its tools read the index from app.state at call time,
    # because the index is only loaded during startup.
    mcp_server = create_mcp_server(
        get_index=lambda: app.state.index,
        get_chat_model=lambda: app.state.chat_model,
        get_settings=resolve_settings,
        get_audit=resolve_audit,
    )
    # WHY: stateless + JSON responses mean no per-client session memory, and each tool call is
    # one HTTP request and response. Auth is checked on every request, so nothing is carried over.
    mcp_app = mcp_server.streamable_http_app(stateless_http=True, json_response=True)
    mcp_session_manager = mcp_server.session_manager

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = resolve_settings()
        model_adapter = adapter or create_model_adapter(cfg)
        # WHY: a missing or mismatched index stops startup, so the API never answers from a broken index.
        index = KnowledgeIndex.load(cfg.data_dir, model_adapter)
        chat_model = model_adapter.get_chat_model()
        app.state.index = index
        app.state.chat_model = chat_model
        app.state.agent = build_agent_graph(index, chat_model)
        # WHY: the MCP app's own lifespan does not run when it is nested, so its session manager is started here.
        async with mcp_session_manager.run():
            yield

    app = FastAPI(title="Secure Knowledge Assistant", lifespan=lifespan)
    app.include_router(rest_router)
    app.add_route(MCP_PATH, BearerAuthGuard(mcp_app, resolve_settings, resolve_audit))
    # WHY: an injected settings or audit object must reach the REST dependencies too, not only the
    # MCP guard. Otherwise `POST /ask` would authenticate against the global `.env` and write its
    # audit lines to the global log, ignoring the object the caller passed in.
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings
    if audit is not None:
        app.dependency_overrides[get_audit_logger] = lambda: audit
    return app


app = create_app()
