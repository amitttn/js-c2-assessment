"""Request-scoped authentication: `Authorization: Bearer <API_KEY>` to `AuthContext`.

Architectural boundary: the only place that turns request credentials into a team.
Team identity is never read from question text, request bodies, or tool arguments,
and is never stored in module-level state (concurrency isolation).
"""

from collections.abc import Mapping
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status

from app.core.audit import AuditLogger, get_audit_logger
from app.core.config import Settings, get_settings, resolve_team_from_api_key
from app.core.constants import (
    INTERFACE_REST,
    OUTCOME_UNAUTHORIZED,
    TEAM_ANONYMOUS,
    TEAM_EMPLOYEES,
    TEAM_FINANCE,
    TEAM_HR,
)

# WHY: labels are safe identifiers for logs and tests. The raw key never leaves config.
KEY_LABELS: dict[str, str] = {
    TEAM_HR: "hr_key",
    TEAM_FINANCE: "finance_key",
    TEAM_EMPLOYEES: "employees_key",
}

_BEARER_SCHEME = "bearer"


@dataclass(frozen=True)
class AuthContext:
    """Immutable identity of the caller for a single request.

    Attributes:
        team: Team identifier (`hr`, `finance`, or `employees`).
        key_label: Safe label for the key that matched. Never the raw API key.
    """

    team: str
    key_label: str


def _unauthorized() -> HTTPException:
    """Build the generic 401 response. The same body is used for every failure."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Unauthorized",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _extract_bearer_token(authorization_header: str | None) -> str | None:
    """Return the token from a `Bearer <token>` header, or None if malformed.

    WHY: the scheme is compared case-insensitively (RFC 7235). Anything other than
    exactly two parts (scheme and token) is rejected instead of guessed at.

    Args:
        authorization_header: Raw `Authorization` header value, or None.

    Returns:
        The token string, or None if the header is missing or malformed.
    """
    if not authorization_header:
        return None
    parts = authorization_header.split()
    if len(parts) != 2 or parts[0].lower() != _BEARER_SCHEME:
        return None
    return parts[1]


def resolve_auth_context(authorization_header: str | None, settings: Settings) -> AuthContext:
    """Resolve the caller's team from a Bearer API key.

    Args:
        authorization_header: Raw `Authorization` header value, or None.
        settings: Loaded application settings with the team key mapping.

    Returns:
        The `AuthContext` for the matching team.

    Raises:
        HTTPException: 401 if the header is missing, malformed, or the key is unknown.
    """
    token = _extract_bearer_token(authorization_header)
    team = resolve_team_from_api_key(settings, token)
    if team is None:
        raise _unauthorized()
    return AuthContext(team=team, key_label=KEY_LABELS[team])


def authenticate_request(
    headers: Mapping[str, str],
    settings: Settings,
    audit: AuditLogger,
    *,
    interface: str,
    tool: str,
) -> AuthContext:
    """Shared request helper for REST and `/mcp`: authenticate and audit failures.

    WHY: one code path for every interface, so a 401 is always audited the same way.
    The request body is not read before authentication, so the query is empty here.

    Args:
        headers: Request headers. Starlette `Headers` is case-insensitive.
        settings: Loaded application settings.
        audit: Logger that records the failed attempt.
        interface: `rest` or `mcp`.
        tool: Endpoint or tool name for the audit entry.

    Returns:
        The `AuthContext` for the matching team.

    Raises:
        HTTPException: 401 if authentication fails. The failure is audited first.
    """
    try:
        return resolve_auth_context(headers.get("authorization"), settings)
    except HTTPException:
        audit.record(
            interface=interface,
            team=TEAM_ANONYMOUS,
            tool=tool,
            query="",
            outcome=OUTCOME_UNAUTHORIZED,
        )
        raise


def get_auth_context(
    request: Request,
    settings: Settings = Depends(get_settings),
    audit: AuditLogger = Depends(get_audit_logger),
) -> AuthContext:
    """FastAPI dependency that authenticates a REST request.

    Args:
        request: Incoming request. Its method and path become the audit `tool`.
        settings: Injected application settings.
        audit: Injected audit logger.

    Returns:
        The `AuthContext` for this request only.

    Raises:
        HTTPException: 401 if authentication fails.
    """
    return authenticate_request(
        request.headers,
        settings,
        audit,
        interface=INTERFACE_REST,
        tool=f"{request.method} {request.url.path}",
    )
