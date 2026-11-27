"""FastAPI routes: `POST /ask` (authenticated, LangGraph-backed) and `GET /health`.

Architectural boundary: HTTP only. Authentication comes from `get_auth_context`, the answer
from `run_agent`, and every call is audited here. The team is never read from the body.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.agent.graph import run_agent
from app.core.audit import AuditLogger, get_audit_logger
from app.core.auth import AuthContext, get_auth_context
from app.core.constants import (
    INTERFACE_REST,
    OUTCOME_ERROR,
    OUTCOME_NOT_FOUND,
    OUTCOME_SUCCESS,
)
from app.services.retrieval import MAX_QUERY_CHARS

logger = logging.getLogger("secure_kb.rest")

router = APIRouter()
_ASK_TOOL = "POST /ask"


class AskRequest(BaseModel):
    """Body of `POST /ask`. The question is the only input; identity comes from the key."""

    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)

    @field_validator("question")
    @classmethod
    def _strip_and_reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class Citation(BaseModel):
    """Document and section behind one part of an answer."""

    doc_id: str
    title: str
    version: str
    section_id: str
    section_heading: str
    source_filename: str


class AskResponse(BaseModel):
    """Response of `POST /ask`. A refusal has the standard text and an empty citation list."""

    answer: str
    citations: list[Citation]
    team: str


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness check. Exposes no team or document information."""
    return {"status": "ok"}


async def parse_ask_body(request: Request) -> AskRequest:
    """Read and validate the JSON body. Runs after authentication, so 401 comes first.

    WHY: FastAPI parses a declared body before any dependency runs. A malformed body
    therefore returned 422 before the Bearer check, and an unauthenticated caller got no
    401 and no audit entry. Reading the raw body here keeps auth first.

    Args:
        request: Incoming request. Starlette caches the body, so reading it here is safe.

    Returns:
        The validated `AskRequest`.

    Raises:
        RequestValidationError: If the body is not valid JSON or fails validation (422).
    """
    raw = await request.body()
    try:
        return AskRequest.model_validate_json(raw)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(include_url=False)) from None


@router.post("/ask", response_model=AskResponse, status_code=status.HTTP_200_OK)
def ask(
    request: Request,
    auth: AuthContext = Depends(get_auth_context),
    body: AskRequest = Depends(parse_ask_body),
    audit: AuditLogger = Depends(get_audit_logger),
) -> AskResponse:
    """Answer a question from the documents the caller's team may read.

    WHY: a plain `def` runs in FastAPI's threadpool, so the blocking LLM and SQLite calls
    do not stall the event loop.

    Args:
        request: Incoming request, used to reach the compiled graph on `app.state`.
        auth: Caller identity resolved from `Authorization: Bearer <API_KEY>`. Runs first.
        body: Validated question, parsed only after `auth` succeeds.
        audit: Audit logger for this call.

    Returns:
        The answer, its citations, and the caller's team.

    Raises:
        HTTPException: 503 if the model or retrieval provider fails. The detail is generic.
    """
    try:
        result = run_agent(request.app.state.agent, auth, body.question)
    except Exception as exc:
        # WHY: provider errors can carry request details, so log only the exception type.
        # The caller gets a generic 503 and an audit entry with outcome "error".
        logger.error("POST /ask failed for team %s: %s", auth.team, type(exc).__name__)
        audit.record(
            interface=INTERFACE_REST,
            team=auth.team,
            tool=_ASK_TOOL,
            query=body.question,
            outcome=OUTCOME_ERROR,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Assistant temporarily unavailable",
        ) from None

    audit.record(
        interface=INTERFACE_REST,
        team=auth.team,
        tool=_ASK_TOOL,
        query=body.question,
        outcome=OUTCOME_NOT_FOUND if result.refused else OUTCOME_SUCCESS,
        citations=[c["section_id"] for c in result.citations],
    )
    return AskResponse(
        answer=result.answer,
        citations=[Citation(**c) for c in result.citations],
        team=auth.team,
    )
