"""Shared constants: team identifiers, access scopes, and standardized replies.

Architectural boundary: pure constants. Imports nothing from the app, so every
layer can depend on it without cycles.
"""

from typing import Final

# Team identifiers. "employees" is the application name for the dataset label "general".
TEAM_HR: Final[str] = "hr"
TEAM_FINANCE: Final[str] = "finance"
TEAM_EMPLOYEES: Final[str] = "employees"

# Access scope assigned to documents visible to every team.
SCOPE_ALL: Final[str] = "all"

# Audit identity used when no valid API key was presented. Never a real team.
TEAM_ANONYMOUS: Final[str] = "anonymous"

# Audit entry interfaces (which transport made the call).
INTERFACE_REST: Final[str] = "rest"
INTERFACE_MCP: Final[str] = "mcp"

# Audit entry outcomes.
OUTCOME_SUCCESS: Final[str] = "success"
OUTCOME_NOT_FOUND: Final[str] = "not_found"
OUTCOME_UNAUTHORIZED: Final[str] = "unauthorized"
OUTCOME_ERROR: Final[str] = "error"

# Sections returned per search. Shared by the LangGraph agent and the MCP search tool.
SEARCH_TOP_K: Final[int] = 5

# WHY: one identical reply for "missing" and "restricted" so existence is never revealed.
STANDARD_REFUSAL_MESSAGE: Final[str] = (
    "I don't know. I could not find relevant information in the documents available to your team."
)
SECTION_NOT_FOUND: Final[str] = "Section not found."
