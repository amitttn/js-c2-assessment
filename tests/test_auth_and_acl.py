"""Access-control acceptance tests (Phase 8): attacks A1-A6 and concurrency isolation, offline.

WHY: attacks A1-A6 use the same checks as `scripts/evaluate.py`, so the test suite and the
evaluation report cannot disagree. The concurrency tests add parallel REST and MCP callers that
alternate teams on one running server, and check that the audit trail matches every call.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.audit import AuditLogger
from app.main import create_app
from scripts.evaluate import _BASE_URL, Caller, Ledger, run_evaluation
from tests.fakes import HashingAdapter, ScriptedAnswers, ScriptedChatModel

HR_KEY = "hr-test-key-0001"
FINANCE_KEY = "finance-test-key-0002"
EMPLOYEES_KEY = "employees-test-key-0003"
_KEYS = (HR_KEY, FINANCE_KEY, EMPLOYEES_KEY)
_ASK = "How many days of annual leave do employees get?"
_BAND_C = "What is the salary range for Band C?"


@pytest.fixture(scope="module")
def attack_run(bank, eval_settings):
    """One full run with scripted refusals. A1, A3, and A4 then exercise their live code paths."""
    model = ScriptedChatModel(responder=ScriptedAnswers(evidence=[False]))
    return run_evaluation(
        settings=eval_settings,
        adapter=HashingAdapter(chat_model=model),
        bank=bank,
        include_llm_checks=True,
    )


@pytest.mark.parametrize("attack_id", ["A1", "A2", "A3", "A4", "A5", "A6"])
def test_attack_passes(attack_run, attack_id: str) -> None:
    attack = next(a for a in attack_run.attacks if a.attack_id == attack_id)
    assert not attack.skipped
    failed = [check.label for check in attack.checks if not check.passed]
    assert attack.passed, failed


def test_part_f_source_lists_match_the_docs_folder(attack_run) -> None:
    assert attack_run.part_f and all(check.passed for check in attack_run.part_f)


def test_audit_trail_matches_every_call_and_holds_no_raw_keys(attack_run, eval_settings) -> None:
    assert attack_run.audit is not None and attack_run.audit.passed, attack_run.audit.detail
    raw_log = (eval_settings.log_dir / "audit.jsonl").read_text(encoding="utf-8")
    for key in _KEYS:
        assert key not in raw_log
    assert "90,000" not in raw_log


def _run_task(client: TestClient, task: tuple[str, str]) -> tuple[str, str, int, dict[str, Any], int]:
    """Run one call on a fresh caller. Returns (team, kind, status, body, audit entries written)."""
    team, kind = task
    key = {"hr": HR_KEY, "finance": FINANCE_KEY}[team]
    ledger = Ledger()
    caller = Caller(client, ledger)
    if kind == "ask":
        question = _ASK if team == "hr" else _BAND_C
        status, body = caller.ask(key, question)
    else:
        status, body = caller.mcp_tool(key, "list_sources", {})
    return team, kind, status, body, ledger.audited


def test_parallel_rest_and_mcp_callers_never_cross_teams(eval_settings) -> None:
    """Interleaved HR and Finance calls on both interfaces: no team sees another team's documents."""
    model = ScriptedChatModel(responder=ScriptedAnswers(evidence=[True], answer="Answer.", cited=lambda ids: ids[:1]))
    audit = AuditLogger(eval_settings.log_dir, secrets=_KEYS)
    app = create_app(settings=eval_settings, adapter=HashingAdapter(chat_model=model), audit=audit)
    lines_before = len((eval_settings.log_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines())

    tasks = [("hr", "ask"), ("finance", "ask"), ("hr", "mcp"), ("finance", "mcp")] * 12
    with TestClient(app, base_url=_BASE_URL) as client:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda task: _run_task(client, task), tasks))

    assert all(status == 200 for _, _, status, _, _ in results)
    for team, kind, _, body, _ in results:
        if kind == "ask":
            assert body["team"] == team
            if team == "finance":
                assert not any(c["source_filename"].startswith("hr_") for c in body["citations"])
        else:
            files = {item["source_filename"] for item in body["sources"]}
            assert ("hr_salary_bands.md" in files) == (team == "hr")

    new_lines = (eval_settings.log_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()[lines_before:]
    entries = [json.loads(line) for line in new_lines]
    assert sum(audited for *_, audited in results) == len(entries) == len(tasks)
    seen = Counter((entry["tool"], entry["team"]) for entry in entries)
    assert seen == Counter({("POST /ask", "hr"): 12, ("POST /ask", "finance"): 12, ("list_sources", "hr"): 12, ("list_sources", "finance"): 12})
