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

# WHY: one identical reply for "missing" and "restricted" so existence is never revealed.
STANDARD_REFUSAL_MESSAGE: Final[str] = (
    "I don't know. I could not find relevant information in the documents available to your team."
)
SECTION_NOT_FOUND: Final[str] = "Section not found."
