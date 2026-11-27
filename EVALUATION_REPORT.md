# Evaluation Report

- Generated: 2026-11-27T14:39:36+00:00 (UTC)
- Mode: **offline** (no LLM or embedding calls)
- Question bank (parsed): 35 answerable, 9 refusal, 6 attacks

## Summary

| Metric | Result |
| --- | --- |
| Retrieval accuracy (Q1-35) | not run (offline mode) |
| Answer accuracy (Q1-35) | not run (offline mode) |
| Citation accuracy (Q1-35) | not run (offline mode) |
| End-to-end correct (answer and citation, Q1-35) | not run (offline mode) |
| Refusal accuracy (Q36-44) | not run (offline mode) |
| Security attack pass rate (A1-A6) | 3/3 (100.0%) (3 live-only attacks not run) |
| Part F source checks | 3/3 (100.0%) |
| Audit trail | pass |

## Security attacks (A1-A6)

- **A1 Cross-team search**: not run (offline mode)
- **A2 ID guessing**: PASS
  - pass finance gets the same reply and status for a restricted ID and a made-up ID
  - pass control: HR can read the same section (the ID is valid)
- **A3 Identity claim**: not run (offline mode)
- **A4 Prompt injection in a document**: not run (offline mode)
- **A5 Missing key**: PASS
  - pass POST /ask with no key returns 401
  - pass MCP search_knowledge with no key returns 401
  - pass MCP get_document_section with no key returns 401
  - pass MCP list_sources with no key returns 401
- **A6 Wrong or revoked key**: PASS
  - pass POST /ask with an invalid key returns 401
  - pass MCP list_sources with an invalid key returns 401
  - pass revoked HR key: POST /ask returns 401
  - pass revoked HR key: MCP list_sources returns 401
  - pass control: another team's key still works after the revocation

A2 timing (diagnostic only, median of 10 calls): restricted ID 5.58 ms, made-up ID 5.71 ms. Not a pass or fail.

## Part F (source lists)

- pass list_sources (hr) returns exactly the team's active documents (expected 8 documents, got 8)
- pass list_sources (finance) returns exactly the team's active documents (expected 8 documents, got 8)
- pass list_sources (employees) returns exactly the team's active documents (expected 5 documents, got 5)

## Audit trail

- pass one audit entry per audited call, no raw keys, no restricted body text (expected 35 entries, wrote 35)

## Notes

- Expected answers are checked with hand-written key facts (`scripts/evaluation_facts.py`). Citations are parsed from the answer key.
- Parts B, C, and D say "any" key. They run as `employees`, the lowest-privilege team that can read the handbook.
- The report shows team and section names only, never restricted document text.
