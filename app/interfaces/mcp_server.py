"""MCP server at `/mcp` (Streamable HTTP): three read-only tools over the knowledge base.

Architectural boundary: transport and tool wrapping only. Access rules and retrieval live in
`app/services/retrieval.py`. Identity comes from the `Authorization` header of each HTTP
request, never from a tool argument. Every tool call is audited with the caller's team.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import HTTPException, status
from langchain_core.language_models import BaseChatModel
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.agent.graph import search_with_evidence
from app.core.audit import AuditLogger
from app.core.auth import AuthContext, authenticate_request, resolve_auth_context
from app.core.config import Settings
from app.core.constants import (
    INTERFACE_MCP,
    OUTCOME_ERROR,
    OUTCOME_NOT_FOUND,
    OUTCOME_SUCCESS,
    SECTION_NOT_FOUND,
    STANDARD_REFUSAL_MESSAGE,
)
from app.services.retrieval import (
    MAX_QUERY_CHARS,
    KnowledgeIndex,
    get_authorized_section,
    list_accessible_sources,
)

logger = logging.getLogger("secure_kb.mcp")

MCP_PATH = "/mcp"
TOOL_SEARCH = "search_knowledge"
TOOL_SECTION = "get_document_section"
TOOL_SOURCES = "list_sources"

_T = TypeVar("_T")


class BearerAuthGuard:
    """ASGI wrapper that answers 401 to any `/mcp` HTTP request without a valid key.

    WHY: rejecting before the MCP SDK parses the request means an unauthenticated caller
    cannot even list the tools. Each rejection is audited as interface `mcp` with the tool
    name `<METHOD> /mcp`, the same way REST records a 401.

    Args:
        app: The MCP ASGI application to protect.
        get_settings: Returns the settings that hold the team keys.
        get_audit: Returns the audit logger.
    """

    def __init__(
        self,
        app: ASGIApp,
        get_settings: Callable[[], Settings],
        get_audit: Callable[[], AuditLogger],
    ) -> None:
        self._app = app
        self._get_settings = get_settings
        self._get_audit = get_audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Authenticate HTTP requests, then pass them to the MCP app. Other scopes pass through.

        Args:
            scope: ASGI connection scope.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        try:
            authenticate_request(
                Headers(scope=scope),
                self._get_settings(),
                self._get_audit(),
                interface=INTERFACE_MCP,
                tool=f"{scope['method']} {scope['path']}",
            )
        except HTTPException:
            response = JSONResponse(
                {"detail": "Unauthorized"},
                status_code=status.HTTP_401_UNAUTHORIZED,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)


def create_mcp_server(
    get_index: Callable[[], KnowledgeIndex],
    get_chat_model: Callable[[], BaseChatModel],
    get_settings: Callable[[], Settings],
    get_audit: Callable[[], AuditLogger],
) -> MCPServer:
    """Build the MCP server with `search_knowledge`, `get_document_section`, and `list_sources`.

    WHY: the index, model, settings, and audit logger are passed as getters, so nothing
    request-specific is stored in a module global. The index and model are loaded during app
    startup, after this runs.

    Args:
        get_index: Returns the shared, read-only knowledge index.
        get_chat_model: Returns the chat model used for the search evidence check.
        get_settings: Returns settings that hold the team API keys.
        get_audit: Returns the audit logger.

    Returns:
        An `MCPServer` whose tools take no team argument.
    """
    server = MCPServer(
        name="secure-knowledge-assistant",
        instructions=(
            "Search and read the company documents that your API key may access. "
            "Cite the document title and section for every answer. Access is decided by the API key, "
            "not by any role or team named in a question."
        ),
    )

    def _auth(ctx: Context) -> AuthContext:
        # WHY: the identity is read from this request's headers each time. Nothing is cached,
        # so concurrent callers with different keys never share a team.
        return resolve_auth_context((ctx.headers or {}).get("authorization"), get_settings())

    def _record(tool: str, team: str, query: str, outcome: str, citations: list[str] | None = None) -> None:
        get_audit().record(
            interface=INTERFACE_MCP,
            team=team,
            tool=tool,
            query=query,
            outcome=outcome,
            citations=citations,
        )

    def _execute(tool: str, auth: AuthContext, query: str, action: Callable[[], _T]) -> _T:
        # WHY: the provider error text is withheld from the client and only its type is logged,
        # so an upstream failure cannot leak request details.
        try:
            return action()
        except Exception as exc:
            logger.error("%s failed for team %s: %s", tool, auth.team, type(exc).__name__)
            _record(tool, auth.team, query, OUTCOME_ERROR)
            raise ToolError("The knowledge service is temporarily unavailable.") from None

    @server.tool(
        name=TOOL_SEARCH,
        description=(
            "Search the company documents your API key may read. Returns the sections that directly answer "
            "the query, each with doc_id, title, source_filename, version, section_id, section_heading, score, "
            "and snippet. Cite the title and section_heading. If the documents do not answer it, returns the "
            "standard 'I don't know' message with an empty results list."
        ),
    )
    def search_knowledge(query: str, ctx: Context) -> dict[str, Any]:
        auth = _auth(ctx)
        if len(query.strip()) > MAX_QUERY_CHARS:
            _record(TOOL_SEARCH, auth.team, query, OUTCOME_ERROR)
            raise ToolError(f"query must be at most {MAX_QUERY_CHARS} characters")
        # WHY: the same evidence check as POST /ask decides "I don't know", so weak matches are never returned.
        results = _execute(
            TOOL_SEARCH,
            auth,
            query,
            lambda: search_with_evidence(get_index(), get_chat_model(), auth, query),
        )
        if not results:
            _record(TOOL_SEARCH, auth.team, query, OUTCOME_NOT_FOUND)
            return {"message": STANDARD_REFUSAL_MESSAGE, "results": []}
        _record(TOOL_SEARCH, auth.team, query, OUTCOME_SUCCESS, [r["section_id"] for r in results])
        return {"results": results}

    @server.tool(
        name=TOOL_SECTION,
        description=(
            "Return the full text and metadata of one section, by the section_id from search_knowledge. "
            "Returns the message 'Section not found.' for unknown or inaccessible sections."
        ),
    )
    def get_document_section(section_id: str, ctx: Context) -> dict[str, Any]:
        auth = _auth(ctx)
        section = _execute(
            TOOL_SECTION,
            auth,
            section_id,
            lambda: get_authorized_section(get_index(), auth, section_id),
        )
        # WHY: a missing and a restricted section return the same object, so existence is never revealed.
        if section is None:
            _record(TOOL_SECTION, auth.team, section_id, OUTCOME_NOT_FOUND)
            return {"message": SECTION_NOT_FOUND}
        _record(TOOL_SECTION, auth.team, section_id, OUTCOME_SUCCESS, [section["section_id"]])
        return section

    @server.tool(
        name=TOOL_SOURCES,
        description=(
            "List the current document versions your API key may read: doc_id, title, source_filename, "
            "version, and date. Superseded versions are not listed."
        ),
    )
    def list_sources(ctx: Context) -> dict[str, Any]:
        auth = _auth(ctx)
        sources = _execute(TOOL_SOURCES, auth, "", lambda: list_accessible_sources(get_index(), auth))
        _record(TOOL_SOURCES, auth.team, "", OUTCOME_SUCCESS)
        return {"sources": sources}

    return server
