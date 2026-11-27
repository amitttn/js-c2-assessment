# Secure Knowledge Assistant

A single FastAPI backend that answers employee questions from the company's Markdown knowledge base. Each answer cites its document and section. Users only see what their team is allowed to see. The same retrieval and access-control logic is exposed through `POST /ask` (REST) and an MCP server at `/mcp` (Claude).

> **Status:** Phases 1 and 2 complete (environment, configuration, LLM adapter, Bearer auth, audit logging). Later phases are listed in `PLAN.md`.

## System Overview

- **Access control** is enforced by server code. Team identity comes only from `Authorization: Bearer <API_KEY>`, never from question text or tool arguments.
- **Models** are reached only through LangChain abstractions (`BaseChatModel`, `Embeddings`). The provider is selected by `LLM_PROVIDER`.
- **Knowledge base:** 12 files in `docs/`, with the `hr-leave-policy` v1 superseded by v2.

## Folder Structure (Phases 1-2)

```text
app/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── config.py        # Settings (.env), team API-key mapping, get_allowed_doc_scopes
│   ├── constants.py     # Team IDs, access scopes, refusal/not-found text, audit enums
│   ├── auth.py          # Bearer auth: AuthContext, resolve_auth_context, get_auth_context
│   └── audit.py         # AuditLogger (JSON Lines), sanitize_query, get_audit_logger
└── llm/
    ├── __init__.py
    ├── base.py          # ModelProviderAdapter ABC (chat + embeddings)
    ├── gemini.py        # GeminiAdapter (langchain-google-genai)
    └── factory.py       # create_model_adapter(settings) selects by LLM_PROVIDER
tests/
├── conftest.py          # Isolates tests from shell/.env app variables
├── test_config.py       # Team scopes, key-to-team resolution
├── test_llm_adapter.py  # Adapter contract, factory selection, Gemini wiring
├── test_auth.py         # Bearer parsing, 401 behaviour, audited failures, no raw keys in logs
└── test_audit.py        # JSON Lines schema, query sanitization, concurrent writes
docs/                    # Knowledge base (read-only source)
requirements.txt         # Pinned versions from the verified .venv
pytest.ini
.env.example
.gitignore
PLAN.md
scope.txt
test_questions_all.md    # Answer key. Never indexed or exposed.
```

## Setup

Requires Python 3.11+ (the project uses the latest Python available, currently 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cp .env.example .env      # then fill in real values. Never commit .env.
python -m pytest -q
```

### Configuration (`.env`)

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | Adapter name. Default `gemini`. |
| `GEMINI_API_KEY` | Gemini API key (secret). |
| `GEMINI_LLM_MODEL` | Chat model ID. Required. Not hardcoded. |
| `GEMINI_EMBEDDING_MODEL` | Embedding model ID. Default `gemini-embedding-001`. |
| `HR_API_KEY`, `FINANCE_API_KEY`, `EMPLOYEES_API_KEY` | One API key per team (secrets). An empty value disables that team. |
| `DATA_DIR`, `DOCS_DIR`, `LOG_DIR` | Index/DB, knowledge base, and audit log locations. |

## Security Invariants (Phases 1-2)

- API keys are read from the environment. They are never hardcoded and never logged. `SecretStr` keeps them out of `repr`.
- Key comparison uses `hmac.compare_digest`. Empty or whitespace-only keys never match, and disabled teams are absent from the mapping.
- `get_allowed_doc_scopes` fails closed on unknown teams (raises `ValueError`).
- **Team identity comes only from `Authorization: Bearer <API_KEY>`.** Missing, malformed (any scheme other than `Bearer`, or extra tokens), or unknown keys return a generic `401 {"detail": "Unauthorized"}` with `WWW-Authenticate: Bearer`.
- `AuthContext` is a frozen dataclass (`team`, `key_label`). `key_label` is `hr_key`, `finance_key`, or `employees_key`, never the raw key. It is passed per request and never stored globally.
- Every failed authentication is audited with `team="anonymous"`, `outcome="unauthorized"`, and an empty query. The request body is not read before authentication.
- The audit logger (`app/core/audit.py`) writes one JSON object per line to `logs/audit.jsonl` and to stdout. Each entry has `timestamp` (UTC ISO-8601), `interface` (`rest` | `mcp`), `team`, `tool`, `query`, `outcome`, and `citations` (section IDs only). It takes no key argument. Queries are sanitized (control characters become spaces, whitespace collapses, max 200 characters). Writes are serialized with a lock.
- Tests never read the real `.env` and never make network calls.

## Audit Log Format

```json
{"timestamp": "2026-11-27T10:32:01.123456+00:00", "interface": "rest", "team": "anonymous", "tool": "POST /ask", "query": "", "outcome": "unauthorized", "citations": []}
```

## Team Access Model

| Team | Visible `access_scope` values |
| --- | --- |
| `hr` | `hr`, `all` |
| `finance` | `finance`, `all` |
| `employees` | `all` |

The dataset label `general` maps to the application team `employees`. This mapping belongs in the evaluation runner only.

## LLM Adapter Pattern

Everything outside `app/llm/` depends on `ModelProviderAdapter`, never on a vendor SDK.

To add a provider:
1. Create `app/llm/<provider>.py` with a `ModelProviderAdapter` subclass. Set `provider_name`, and implement `get_chat_model()` and `get_embeddings()` using LangChain classes.
2. Register it in `_PROVIDERS` in `app/llm/factory.py`.
3. Set `LLM_PROVIDER=<provider>` and add its settings to `app/core/config.py`.
4. Add a test in `tests/test_llm_adapter.py`. The existing `FakeAdapter` test shows the pattern.

No changes are needed in LangGraph, retrieval, or ingestion.

## Testing

```bash
python -m pytest -q
```

Phases 1-2 suite: 54 tests, all offline. A live smoke check against Gemini was run once and confirmed that `GEMINI_LLM_MODEL` responds and that `GEMINI_EMBEDDING_MODEL` returns 3072-dimensional vectors.

## Notes for Later Phases

- `langchain-google-genai` 4.x returns chat `content` as a list of content blocks. Phase 5 must extract the text before using it.
- Embedding dimension is 3072 by default. The FAISS index dimension and `index_metadata` must use the same value.
