"""Shared text and identifier normalizers used by ingestion and retrieval.

Architectural boundary: pure string transforms with no I/O or app imports.
"""

import re
import unicodedata


_SLUG_RE = re.compile(r"[^a-z0-9]+")
_VERSION_FROM_FILENAME = re.compile(r"_v(\d+)\.md$", re.IGNORECASE)


def slugify(text: str) -> str:
    """Turn arbitrary heading text into a stable URL-safe slug.

    Args:
        text: Raw heading or path segment.

    Returns:
        Lowercase slug with single hyphens between tokens.
    """
    normalized = unicodedata.normalize("NFKC", text).strip().lower()
    slug = _SLUG_RE.sub("-", normalized).strip("-")
    return slug or "section"


def version_to_suffix(version: str) -> str:
    """Map a frontmatter version string to the suffix used in `document_version_id`.

    Trailing ``.0`` components are dropped, so ``"2.0"`` → ``"v2"``. Every other
    component is kept, so ``"2.1"`` → ``"v2-1"`` and ``"2.10"`` → ``"v2-10"`` stay distinct.

    WHY: the previous ``rstrip("0")`` turned ``"2.10"`` into ``"v2-1"``, colliding with ``"2.1"``.

    Args:
        version: Version string from YAML frontmatter.

    Returns:
        Normalized version suffix without a leading doc_id.
    """
    cleaned = version.strip().lower()
    if not cleaned:
        return "v1"
    parts = cleaned.split(".")
    while len(parts) > 1 and set(parts[-1]) <= {"0"}:
        parts.pop()
    suffix = "-".join(parts)
    return "v" + re.sub(r"[^a-z0-9-]", "-", suffix)


def version_from_filename(filename: str) -> str | None:
    """Extract a version suffix from filenames like ``hr_leave_policy_v2.md``.

    Args:
        filename: Basename of the Markdown file.

    Returns:
        Suffix such as ``"v2"``, or None if no ``_vN`` pattern is present.
    """
    match = _VERSION_FROM_FILENAME.search(filename)
    if not match:
        return None
    return f"v{match.group(1)}"


def parse_version_tuple(version: str) -> tuple[int, ...]:
    """Parse a version string into comparable integer components.

    Args:
        version: Frontmatter version, e.g. ``"1.4"`` or ``"2.0"``.

    Returns:
        Tuple of integer parts for sorting (padded implicitly by length).
    """
    cleaned = version.strip()
    if not cleaned:
        return (0,)
    parts: list[int] = []
    for piece in cleaned.replace("-", ".").split("."):
        piece = piece.strip()
        if not piece:
            continue
        if piece.isdigit():
            parts.append(int(piece))
        else:
            digits = "".join(ch for ch in piece if ch.isdigit())
            parts.append(int(digits) if digits else 0)
    return tuple(parts) if parts else (0,)