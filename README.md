# Secure Knowledge Assistant

A single FastAPI backend that answers employee questions from the company's Markdown knowledge base. Each answer cites its document and section. Users only see what their team is allowed to see. The same retrieval and access-control logic is exposed through `POST /ask` (REST) and an MCP server at `/mcp` (Claude).

> **Status:** Phases 1–3 complete (through SQLite, FAISS, and document ingestion). Later phases are listed in `PLAN.md`.

## System Overview

- **Access control** is enforced by server code. Team identity comes only from `Authorization: Bearer <API_KEY>`, never from question text or tool arguments.
- **Models** are reached only through LangChain abstractions (`BaseChatModel`, `Embeddings`). The provider is selected by `LLM_PROVIDER`.
- **Knowledge base:** 12 files in `docs/`, with the `hr-leave-policy` v1 superseded by v2.

## Folder Structure (Phases 1–3)

```text
app/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── config.py        # Settings (.env), team API-key mapping, get_allowed_doc_scopes
│   ├── constants.py     # Team IDs, access scopes, refusal/not-found text, audit enums
│   ├── auth.py          # Bearer auth: AuthContext, resolve_auth_context, get_auth_context
│   ├── audit.py         # AuditLogger (JSON Lines), sanitize_query, get_audit_logger
│   └── text.py          # slugify, version helpers for deterministic section/document IDs
├── llm/
│   ├── __init__.py
│   ├── base.py          # ModelProviderAdapter ABC (chat + embeddings)
│   ├── gemini.py        # GeminiAdapter (langchain-google-genai)
│   └── factory.py       # create_model_adapter(settings) selects by LLM_PROVIDER
├── storage/
│   ├── db.py            # SQLite schema (5 tables) and MetadataRepository
│   └── vector_store.py  # FAISS IndexFlatIP wrapper (cosine via L2-normalized IP)
└── services/
    └── ingestion.py     # Markdown parse, filename ACL, versioning, chunking, embed
scripts/
└── ingest.py            # CLI: python -m scripts.ingest
tests/
├── conftest.py
├── test_config.py
├── test_llm_adapter.py
├── test_auth.py
├── test_audit.py
└── test_ingestion.py    # ACL, v1/v2 active flag, section IDs, idempotency, FAISS
docs/                    # Knowledge base (read-only source)
data/                    # metadata.db + chunks.index (gitignored; created by ingest)
requirements.txt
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
- The audit logger (`app/core/audit.py`) writes one JSON object per line to `logs/audit.jsonl` and to stdout. Each entry has `timestamp` (UTC ISO-8601), `interface` (`rest` | `mcp`), `team`, `tool`, `query`, `outcome`, and `citations` (section IDs only). It takes no key argument. Queries are redacted first: any configured API key and any `Bearer <token>` becomes `[REDACTED]`. Then they are sanitized (control characters become spaces, whitespace collapses, max 200 characters). Writes are serialized with a lock.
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

## Ingestion and Storage (Phase 3)

Build or rebuild the search index from `docs/`:

```bash
source .venv/bin/activate
python -m scripts.ingest
# Optional Part G experiment: python -m scripts.ingest --granularity chapter
```

Outputs (under `DATA_DIR`, default `./data/`):

| Artifact | Purpose |
| --- | --- |
| `metadata.db` | SQLite metadata (5 tables) |
| `chunks.index` | FAISS `IndexFlatIP` over **active** chunks only |

### Access scope (filename wins)

| Filename pattern | `access_scope` |
| --- | --- |
| `hr_*` | `hr` |
| `finance_*` | `finance` |
| `all_*` or no prefix (e.g. `employee_handbook.md`) | `all` |

Frontmatter `team` and `confidentiality` must agree with the filename. Any disagreement raises a `ValueError` and **aborts the whole ingest before anything is written** (the CLI exits with code 1 and the existing index is kept). A file with no prefix and no team marker gets `all`, per the plan.

### Versioning

- `document_version_id` = `{doc_id}-{version_suffix}` (e.g. `hr-leave-policy-v2`).
- Version suffixes drop trailing `.0` only: `2.0` → `v2`, `2.1` → `v2-1`, `2.10` → `v2-10`. Versions are read as strings, so YAML never turns `1.10` into `1.1`.
- Same `doc_id` with multiple files: highest non-`superseded` version is `is_active = 1` (Leave Policy v1 is stored but not embedded).
- Two files that resolve to the same `document_version_id` abort the ingest.

### Section and chunk IDs

- `section_id` = `{document_version_id}::{slugify(heading_path)}`
- `chunk_id` = `{section_id}::chunk-{index}`
- Embedding input is prefixed with `"{title} > {heading_path}"`, so chunks that omit the topic words still match. Stored chunk text (used for display and citations) is not prefixed.
- Default granularity splits at `###` when present, otherwise `##` (see `--granularity chapter` for Part G).

### SQLite schema (summary)

1. `documents` — ACL source of truth (`access_scope`, `is_active`)
2. `sections` — full section bodies
3. `chunks` — searchable text spans (all versions; inactive versions are not in FAISS)
4. `faiss_mappings` — `vector_id` → `chunk_id`
5. `index_metadata` — embedding provider/model/dimension; mismatch triggers rebuild

Ingest is **idempotent** and **all-or-nothing** in practice:
1. Parse, validate ACL and version IDs (no writes yet).
2. Embed every active chunk. Calls retry on HTTP 429/503 (Gemini free-tier limits). If this fails, nothing is written.
3. Replace all SQLite rows and `index_metadata` in one transaction.
4. Write `chunks.index` via a temp file and rename.

Step 3 and step 4 are two separate writes, so a crash between them can leave the database and index out of step. `index_metadata.vector_count` records the expected count so Phase 4 can detect that on load. Rerun `python -m scripts.ingest` to recover.

Baseline inventory: **12** Markdown files, **11** active document versions, **238** embedded chunks (subsection granularity, default chunk size).

## Testing

```bash
python -m pytest -q
```

Phases 1–3: **88** tests, all offline (ingest tests use `FakeEmbeddings`). Run `python -m scripts.ingest` separately when you want a live Gemini index; expect several minutes on first build if the API rate-limits.

## Notes for Later Phases

- `langchain-google-genai` 4.x returns chat `content` as a list of content blocks. Phase 5 must extract the text before using it.
- Embedding dimension is 3072 by default. The FAISS index dimension and `index_metadata` must use the same value.
