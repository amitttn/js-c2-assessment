"""Hand-written answer checks for the evaluation runner (Phase 8).

Architectural boundary: data only. Imported by `scripts/evaluate.py`. Nothing in the app imports it.

WHY: the expected answers in `test_questions_all.md` are prose ("24 days (not 20, which is the
old version)"), so a script cannot check them directly. Each question lists the facts an answer
must contain. A fact passes when the answer contains any one of its alternatives
(case-insensitive). A question passes when every fact passes.

WHY: Part C of the answer key has no citation column. Its expected sections are the numbers in
parentheses in the correct-answer text, so they are listed here as `(doc_hint, section)` pairs.
`doc_hint` is `None` when only the section number matters.
"""

from __future__ import annotations

from typing import Final

# Question number -> required facts. Each fact is a tuple of acceptable alternatives.
KEY_FACTS: Final[dict[int, tuple[tuple[str, ...], ...]]] = {
    1: (("24 days", "twenty-four days", "twenty four days"),),
    2: (("5 days", "five days"), ("31 march", "march 31")),
    3: (("90,000", "90000"), ("130,000", "130000")),
    4: (("10 working days", "ten working days"),),
    5: (("1 hour", "one hour", "within an hour"), ("5000",)),
    6: (("60",),),
    7: (("department head",), ("3 written", "three written", "3 quotes", "three quotes")),
    8: (("7 years", "seven years"),),
    9: (("6 hours", "six hours"), ("vice president", "vp")),
    10: (("5 minutes", "five minutes"),),
    11: (("9:30", "09:30"), ("18:00", "18.00", "6:00 pm", "6pm", "6 pm")),
    12: (("7 days", "seven days"), ("writing", "written")),
    13: (("14 characters", "14"), ("multi-factor", "multi factor", "mfa", "two-factor", "2fa")),
    14: (("12", "twelve"), ("holiday", "holidays")),
    15: (("20",), ("30",), ("people",)),
    16: (("500",), ("30",)),
    17: (("60 days", "60-day", "60 day"), ("two weeks", "2 weeks", "every two weeks", "fortnight")),
    18: (("75%", "75 per cent", "75 percent"), ("3,000", "3000"), ("12 months", "twelve months")),
    19: (("100%", "100 percent"), ("5%", "5 per cent", "5 percent")),
    20: (("6", "six"), ("5100",)),
    21: (("36",), ("24",)),
    22: (("garden",),),
    23: (("restricted",),),
    24: (("150",), ("4 hours", "four hours"), ("2 hours", "two hours")),
    25: (("1,500", "1500"), ("probation",)),
    26: (("8,000", "8000"), ("12 months", "twelve months")),
    27: (("200",), ("voucher",)),
    28: (("2 days", "two days", "2 paid"), ("250",)),
    29: (("60 days", "60-day", "sixty days"),),
    30: (("2 weeks", "two weeks", "2 week", "two week"), ("year",)),
    31: (("5 working days", "five working days"), ("post-incident", "post incident")),
    32: (("90 days", "90-day", "ninety days"),),
    33: (("1 hour", "one hour"), ("24 hours", "24-hour", "24 hour", "twenty-four hours")),
    34: (("6 months", "six months"),),
    35: (("10 minutes", "ten minutes"), ("5 minutes", "five minutes"), ("engineering manager",)),
}

# Part C question number -> citation groups. Each group is a tuple of `(doc_hint, section)`
# alternatives. A group passes when any alternative matches, and every group must pass.
PART_C_CITATIONS: Final[dict[int, tuple[tuple[tuple[str | None, str | None], ...], ...]]] = {
    31: (((None, "19.8"), ("Incident Runbook", None)),),
    32: (((None, "3.6"),),),
    33: (((None, "11.3"),), ((None, "10.6"),)),
    34: (((None, "3.5"),),),
    35: (((None, "19.3"),),),
}
