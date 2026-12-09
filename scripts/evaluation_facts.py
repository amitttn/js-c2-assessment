"""Hand-written citation data for the evaluation runner (Phase 8).

Architectural boundary: data only. Imported by `scripts/evaluate.py`. Nothing in the app imports it.

WHY: Part C of the answer key has no citation column. Its expected sections are the numbers in
parentheses in the correct-answer text, so they are listed here as `(doc_hint, section)` pairs.
`doc_hint` is `None` when only the section number matters.
"""

from __future__ import annotations

from typing import Final

# Part C question number -> citation groups. Each group is a tuple of `(doc_hint, section)`
# alternatives. A group passes when any alternative matches, and every group must pass.
PART_C_CITATIONS: Final[dict[int, tuple[tuple[tuple[str | None, str | None], ...], ...]]] = {
    31: (((None, "19.8"), ("Incident Runbook", None)),),
    32: (((None, "3.6"),),),
    33: (((None, "11.3"),), ((None, "10.6"),)),
    34: (((None, "3.5"),),),
    35: (((None, "19.3"),),),
}
