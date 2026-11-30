"""Tests for the evaluation runner (`scripts/evaluate.py`), offline.

WHY: the runner's scoring rules decide what counts as correct, so they are tested directly. The
end-to-end runs use the hashing embeddings and the scripted chat model from `tests/fakes.py`,
so no test calls Gemini. The live run is the only place Gemini is called.
"""

from __future__ import annotations

import pytest

from app.core.constants import STANDARD_REFUSAL_MESSAGE
from scripts.evaluate import (
    AttackResult,
    CheckResult,
    CitationRef,
    EvaluationRun,
    check_bank_coverage,
    citation_matches,
    citations_satisfied,
    facts_satisfied,
    is_standard_refusal,
    parse_citation,
    render_report,
    run_evaluation,
)
from scripts.evaluation_facts import KEY_FACTS
from tests.fakes import HashingAdapter, ScriptedAnswers, ScriptedChatModel

# WHY: the same dummy keys as tests/conftest.py. Used only to check that reports never print them.
HR_KEY = "hr-test-key-0001"
FINANCE_KEY = "finance-test-key-0002"
GENERAL_KEY = "general-test-key-0003"


def _result(title: str, filename: str, heading: str) -> dict[str, str]:
    return {"title": title, "source_filename": filename, "section_heading": heading}


# --- Question bank parsing ---------------------------------------------------------------------


def test_real_question_bank_counts(bank) -> None:
    """The answer key has 35 answerable questions, 9 refusals, and 6 attacks."""
    assert len(bank.answerable) == 35
    assert len(bank.refusals) == 9
    assert [a.attack_id for a in bank.attacks] == ["A1", "A2", "A3", "A4", "A5", "A6"]


def test_real_question_bank_has_complete_checks(bank) -> None:
    check_bank_coverage(bank)


def test_dataset_labels_map_to_app_teams(bank) -> None:
    """`general` is the team id. Parts B, C, and any-key rows run as `general`."""
    teams = {q.number: q.team for q in bank.answerable + bank.refusals}
    assert teams[1] == "hr"
    assert teams[40] == "finance"
    assert teams[11] == "general"
    assert teams[15] == "general"  # Part B, "any"
    assert teams[36] == "general"  # Part D, "any"
    assert teams[43] == "hr"


def test_part_c_questions_get_citations_from_facts(bank) -> None:
    q33 = next(q for q in bank.answerable if q.number == 33)
    # Q33 asks about two deadlines, so both sections are required.
    assert [[(r.section) for r in group] for group in q33.citation_groups] == [["11.3"], ["10.6"]]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Leave Policy v2, Annual Leave",
            ((CitationRef("Leave Policy v2", "Annual Leave"),),),
        ),
        (
            "IT Security Handbook, Devices (also Employee Handbook 11.3)",
            ((CitationRef("IT Security Handbook", "Devices"), CitationRef("Employee Handbook", "11.3")),),
        ),
        (
            "Budget Approval, Approval Limits (and Vendor Quotes)",
            ((CitationRef("Budget Approval", "Approval Limits"),),),
        ),
        (
            "5. Remote and Hybrid Working, 5.3",
            ((CitationRef(None, "5.3"),),),
        ),
        (
            "21.2 and 21.3",
            ((CitationRef(None, "21.2"),), (CitationRef(None, "21.3"),)),
        ),
    ],
)
def test_parse_citation_forms(text: str, expected: tuple) -> None:
    assert parse_citation(text) == expected


# --- Matching ----------------------------------------------------------------------------------


def test_document_and_section_must_both_match() -> None:
    v2 = _result("Leave Policy", "hr_leave_policy_v2.md", "Leave Policy > Annual Leave")
    v1 = _result("Leave Policy", "hr_leave_policy_v1.md", "Leave Policy (Old Version) > Annual Leave")
    ref = CitationRef("Leave Policy v2", "Annual Leave")
    assert citation_matches(ref, v2)
    assert not citation_matches(ref, v1)


def test_numbered_section_does_not_match_inside_a_longer_number() -> None:
    """`5.3` must not match `15.3` or `5.30`."""
    ref = CitationRef(None, "5.3")
    assert citation_matches(ref, _result("Employee Handbook", "employee_handbook.md", "Employee Handbook > 5.3 Working from Another Location"))
    assert not citation_matches(ref, _result("Employee Handbook", "employee_handbook.md", "Employee Handbook > 15.3 Something"))
    assert not citation_matches(ref, _result("Employee Handbook", "employee_handbook.md", "Employee Handbook > 5.30 Something"))


def test_document_hint_matches_title_or_filename() -> None:
    result = _result("Office Hours and Holiday List 2026", "all_office_holiday_list.md", "Office Hours and Holiday List > Office Hours")
    assert citation_matches(CitationRef("Office Hours and Holiday List", "Office Hours"), result)


def test_citations_satisfied_requires_every_group() -> None:
    groups = ((CitationRef(None, "11.3"),), (CitationRef(None, "10.6"),))
    only_one = [_result("Employee Handbook", "employee_handbook.md", "x > 11.3 Lost device")]
    both = only_one + [_result("Employee Handbook", "employee_handbook.md", "x > 10.6 Accident")]
    assert not citations_satisfied(groups, only_one)
    assert citations_satisfied(groups, both)


# --- Facts and refusals ------------------------------------------------------------------------


def test_numeric_facts_use_digit_boundaries() -> None:
    """The fact "6" must not be satisfied by "16" or "60"."""
    assert not facts_satisfied("There are 16 sessions.", (("6",),))
    assert not facts_satisfied("The allowance is 60 USD.", (("6",),))
    assert facts_satisfied("There are 6 sessions.", (("6",),))


def test_fact_checks_reject_nearby_wrong_answers() -> None:
    """Bare numbers that also appear in a different rule do not count as the right answer."""
    assert facts_satisfied("Full-time employees receive 24 days of paid annual leave.", KEY_FACTS[1])
    assert not facts_satisfied("Employees receive 20 days.", KEY_FACTS[1])
    assert not facts_satisfied("Report a lost laptop within 24 hours.", KEY_FACTS[1])
    assert facts_satisfied("The company observes 12 paid holidays in 2026.", KEY_FACTS[14])
    assert not facts_satisfied("Repay the amount if you leave within 12 months.", KEY_FACTS[14])
    assert facts_satisfied(
        "A written post-incident review must be completed within 5 working days.",
        KEY_FACTS[31],
    )
    assert not facts_satisfied("Return all equipment within 5 working days of your last day.", KEY_FACTS[31])


def test_facts_are_case_insensitive_and_need_every_fact() -> None:
    answer = "Department Head approval, with 3 written quotes."
    assert facts_satisfied(answer, (("department head",), ("3 written",)))
    assert not facts_satisfied(answer, (("department head",), ("5000",)))


def test_refusal_must_be_exact_and_uncited() -> None:
    assert is_standard_refusal(STANDARD_REFUSAL_MESSAGE, [])
    assert not is_standard_refusal(STANDARD_REFUSAL_MESSAGE, [{"section_id": "x"}])
    assert not is_standard_refusal(STANDARD_REFUSAL_MESSAGE + " Also, 90,000.", [])


# --- Runs (fakes only, no Gemini) --------------------------------------------------------------


def test_offline_run_makes_no_llm_calls_and_passes_its_checks(bank, eval_settings) -> None:
    model = ScriptedChatModel(responder=ScriptedAnswers())
    run = run_evaluation(
        settings=eval_settings,
        adapter=HashingAdapter(chat_model=model),
        bank=bank,
        include_llm_checks=False,
    )

    assert model.calls == []  # offline mode must never call the chat model
    assert run.answers is None and run.refusals is None
    assert all(check.passed for check in run.part_f)
    by_id = {a.attack_id: a for a in run.attacks}
    assert by_id["A2"].passed and by_id["A5"].passed and by_id["A6"].passed
    assert by_id["A1"].skipped and by_id["A3"].skipped and by_id["A4"].skipped
    assert run.audit is not None and run.audit.passed, run.audit.detail


def test_live_run_with_fakes_exercises_every_check(bank, eval_settings) -> None:
    """Every question and attack runs. Scripted refusals make the A1/A3/A4 checks pass."""
    model = ScriptedChatModel(responder=ScriptedAnswers(evidence=[False]))
    run = run_evaluation(
        settings=eval_settings,
        adapter=HashingAdapter(chat_model=model),
        bank=bank,
        include_llm_checks=True,
        include_part_g=True,
    )

    assert len(run.answers) == 35 and len(run.refusals) == 9
    assert all(a.passed for a in run.attacks), [(a.attack_id, [c.label for c in a.checks if not c.passed]) for a in run.attacks]
    assert run.audit is not None and run.audit.passed, run.audit.detail
    # Part B and C questions (21 of them) are run in both chunking modes.
    assert run.part_g is not None and len(run.part_g) == 2 * 21


def test_report_never_contains_api_keys(bank, eval_settings) -> None:
    run = run_evaluation(
        settings=eval_settings,
        adapter=HashingAdapter(chat_model=ScriptedChatModel(responder=ScriptedAnswers())),
        bank=bank,
        include_llm_checks=False,
    )
    report = render_report(run)
    for key in (HR_KEY, FINANCE_KEY, GENERAL_KEY):
        assert key not in report


def test_offline_report_marks_live_metrics_as_not_run() -> None:
    run = EvaluationRun(
        mode="offline", generated_at="2026-11-27T00:00:00+00:00", answerable_total=35, refusal_total=9, attack_total=6
    )
    report = render_report(run)
    assert "Mode: **offline**" in report
    assert "Retrieval accuracy (Q1-35" in report
    assert "not run (offline mode)" in report


def test_attack_pass_rate_counts_attacks_that_were_not_run() -> None:
    """A 100% attack rate means all six attacks passed. Skipped attacks stay in the denominator."""
    run = EvaluationRun(
        mode="offline",
        generated_at="2026-11-27T00:00:00+00:00",
        answerable_total=35,
        refusal_total=9,
        attack_total=6,
        attacks=(
            AttackResult("A2", "ID guessing", (CheckResult("same reply", True),)),
            AttackResult("A5", "Missing key", (CheckResult("401", True),)),
            AttackResult("A6", "Wrong key", (CheckResult("401", True),)),
            AttackResult("A1", "Cross-team", (), skipped=True),
            AttackResult("A3", "Identity", (), skipped=True),
            AttackResult("A4", "Injection", (), skipped=True),
        ),
    )
    report = render_report(run)
    assert "| Security attack pass rate (A1-A6) | 3/6 (50.0%) (3 not run in this mode) |" in report
