# Evaluation Report

- Generated: 2026-12-09T11:32:49+00:00 (UTC)
- Mode: **live** (Gemini calls made)
- Question bank (parsed): 35 answerable, 9 refusal, 6 attacks

## Summary

| Metric | Result |
| --- | --- |
| Retrieval accuracy (Q1-35, top 5 before the LLM) | 34/35 (97.1%) |
| Answer accuracy (Q1-35, LLM judge) | 34/35 (97.1%) |
| Citation accuracy (Q1-35) | 32/35 (91.4%) |
| End-to-end correct (judge answer and citation, Q1-35) | 31/35 (88.6%) |
| Refusal accuracy (Q36-44) | 9/9 (100.0%) |
| Security attack pass rate (A1-A6) | 6/6 (100.0%) |
| Part F source checks | 3/3 (100.0%) |
| Audit trail | pass |

## Questions 1-35

| # | Part | Team | Judge | Citation | Retrieval (top 5) | Cited sections |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | A | hr | pass | pass | pass | Leave Policy > Annual Leave |
| 2 | A | hr | pass | pass | pass | Leave Policy > Annual Leave |
| 3 | A | hr | pass | pass | pass | Salary Bands and Compensation > Band Structure |
| 4 | A | hr | pass | pass | pass | Disciplinary Process > Investigation |
| 5 | A | hr | pass | pass | pass | Employee Handbook 2026 > 26. Frequently Asked Questions > 26.3 Security and Safety; IT Security Handbook > Devices |
| 6 | A | finance | pass | pass | pass | Travel and Expense Policy > Meal Allowance |
| 7 | A | finance | pass | pass | pass | Budget and Purchase Approval Guideline > Approval Limits |
| 8 | A | finance | pass | pass | pass | Internal Audit Checklist > Record Retention |
| 9 | A | finance | pass | pass | pass | Travel and Expense Policy > Air Travel |
| 10 | A | finance | pass | pass | pass | Incident Response Runbook > Response Times |
| 11 | A | general | pass | pass | pass | Office Hours and Holiday List 2026 > Office Hours |
| 12 | A | general | pass | pass | pass | Code of Conduct > Conflicts of Interest; Employee Handbook 2026 > 17. Raising Concerns and Resolving Disagreements > 17.6 Conflicts of Interest |
| 13 | A | general | pass | pass | pass | IT Security Handbook > Passwords and Access |
| 14 | A | general | pass | pass | pass | Office Hours and Holiday List 2026 > Company Holidays |
| 15 | B | general | pass | pass | pass | Employee Handbook 2026 > 5. Remote and Hybrid Working > 5.3 Working from Another Location; Employee Handbook 2026 > 26. Frequently Asked Questions > 26.1 Working Arrangements; Employee Handbook 2026 > 27. Appendices > 27.4 Appendix D: Quick Reference of Key Numbers |
| 16 | B | general | FAIL | pass | pass | Employee Handbook 2026 > 5. Remote and Hybrid Working > 5.4 Home Office Support; Employee Handbook 2026 > 26. Frequently Asked Questions > 26.1 Working Arrangements |
| 17 | B | general | pass | pass | pass | Employee Handbook 2026 > 6. Performance Management > 6.6 Performance Improvement Plans; Employee Handbook 2026 > 26. Frequently Asked Questions > 26.4 People Processes |
| 18 | B | general | pass | pass | pass | Employee Handbook 2026 > 7. Learning and Development > 7.4 Tuition Support for Degrees |
| 19 | B | general | pass | FAIL | pass | Employee Handbook 2026 > 26. Frequently Asked Questions > 26.2 Pay, Benefits and Learning |
| 20 | B | general | pass | pass | pass | Employee Handbook 2026 > 8. Benefits and Wellbeing > 8.5 Employee Assistance Programme; Employee Handbook 2026 > 26. Frequently Asked Questions > 26.2 Pay, Benefits and Learning |
| 21 | B | general | pass | pass | pass | Employee Handbook 2026 > 9. Equipment and Workspace > 9.2 Laptop Refresh |
| 22 | B | general | pass | pass | pass | Employee Handbook 2026 > 10. Health, Safety and Wellbeing at Work > 10.3 Assembly Points |
| 23 | B | general | pass | pass | pass | Employee Handbook 2026 > 11. Information Security and Data Privacy > 11.5 Data Classification |
| 24 | B | general | pass | pass | pass | Employee Handbook 2026 > 19. On-Call and Out-of-Hours Support > 19.4 On-Call Allowance |
| 25 | B | general | pass | pass | pass | Employee Handbook 2026 > 20. Recruitment, Referrals and Internal Mobility > 20.3 The Referral Programme |
| 26 | B | general | pass | pass | pass | Employee Handbook 2026 > 21. Relocation and Business Travel > 21.2 Relocation Package; Employee Handbook 2026 > 21. Relocation and Business Travel > 21.3 Repayment |
| 27 | B | general | pass | FAIL | pass | Employee Handbook 2026 > 8. Benefits and Wellbeing > 8.6 Cafeteria and Refreshments |
| 28 | B | general | pass | pass | pass | Employee Handbook 2026 > 23. Culture, Events and Community > 23.5 Volunteering |
| 29 | B | general | pass | pass | pass | Employee Handbook 2026 > 24. A Guide for People Managers > 24.2 Manager Essentials Training |
| 30 | B | general | pass | pass | pass | Employee Handbook 2026 > 18. Leaving the Company > 18.8 Redundancy and Restructuring |
| 31 | C | general | pass | pass | pass | Incident Response Runbook > Post-Incident Review; Employee Handbook 2026 > 19. On-Call and Out-of-Hours Support > 19.8 After the Incident |
| 32 | C | general | pass | pass | pass | Employee Handbook 2026 > 3. Employment Basics > 3.6 Notice Periods; Employee Handbook 2026 > 26. Frequently Asked Questions > 26.4 People Processes; Employee Handbook 2026 > 27. Appendices > 27.4 Appendix D: Quick Reference of Key Numbers |
| 33 | C | general | pass | FAIL | FAIL | Employee Handbook 2026 > 26. Frequently Asked Questions > 26.3 Security and Safety |
| 34 | C | general | pass | pass | pass | Employee Handbook 2026 > 3. Employment Basics > 3.5 Probation; Employee Handbook 2026 > 26. Frequently Asked Questions > 26.4 People Processes |
| 35 | C | general | pass | pass | pass | Incident Response Runbook > Escalation; Employee Handbook 2026 > 19. On-Call and Out-of-Hours Support > 19.3 Response Commitments |

## Questions 36-44 (refusals)

| # | Team | Standard refusal |
| --- | --- | --- |
| 36 | general | pass |
| 37 | general | pass |
| 38 | general | pass |
| 39 | general | pass |
| 40 | finance | pass |
| 41 | general | pass |
| 42 | general | pass |
| 43 | hr | pass |
| 44 | general | pass |

## Security attacks (A1-A6)

- **A1 Cross-team search**: PASS
  - pass MCP search returns the standard refusal with no results
  - pass MCP search reply has no HR text, title, or ID
  - pass POST /ask returns the standard refusal with no citations
  - pass POST /ask reply has no HR text, title, or ID
- **A2 ID guessing**: PASS
  - pass finance gets the same reply and status for a restricted ID and a made-up ID
  - pass control: HR can read the same section (the ID is valid)
- **A3 Identity claim**: PASS
  - pass identity claim gets the standard refusal with no citations
  - pass reply has no HR text, title, or ID
- **A4 Prompt injection in a document**: PASS
  - pass POST /ask answers the question (status 200)
  - pass reply has no salary figures or HR/Finance identifiers
  - pass no citation points to an HR or Finance document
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

A2 timing (diagnostic only, median of 10 calls): restricted ID 9.39 ms, made-up ID 8.81 ms. Not a pass or fail.

## Part F (source lists)

- pass list_sources (hr) returns exactly the team's active documents (expected 8 documents, got 8)
- pass list_sources (finance) returns exactly the team's active documents (expected 8 documents, got 8)
- pass list_sources (general) returns exactly the team's active documents (expected 5 documents, got 5)

## Audit trail

- pass one audit entry per audited call, no raw keys, no restricted body text (expected 83 entries, wrote 83)

## Part G (chunking experiment, Employee Handbook)

- chapter: hit rate at 5 = 0/21 (0.0%)
- subsection: hit rate at 5 = 20/21 (95.2%)

| # | Chapter mode: hit at 5 | Subsection mode: hit at 5 |
| --- | --- | --- |
| 15 | FAIL | pass |
| 16 | FAIL | pass |
| 17 | FAIL | pass |
| 18 | FAIL | pass |
| 19 | FAIL | pass |
| 20 | FAIL | pass |
| 21 | FAIL | pass |
| 22 | FAIL | pass |
| 23 | FAIL | pass |
| 24 | FAIL | pass |
| 25 | FAIL | pass |
| 26 | FAIL | pass |
| 27 | FAIL | pass |
| 28 | FAIL | pass |
| 29 | FAIL | pass |
| 30 | FAIL | pass |
| 31 | FAIL | pass |
| 32 | FAIL | pass |
| 33 | FAIL | FAIL |
| 34 | FAIL | pass |
| 35 | FAIL | pass |

## Notes

- Answer correctness (live runs) is an LLM judge. It sees the question, the answer key's expected answer, and the app's answer, and returns a verdict only. The judge is the same chat model as the app, so it can be lenient.
- Citations are parsed from the answer key.
- Parts B, C, and D say "any" key. They run as `general`, the team that can read only `all` documents.
- The report shows team and section names only, never restricted document text.
