# Neuralyn

Neuralyn is a local research workspace that turns a question into a source-backed answer. It searches the web, reasons over normalized evidence, critiques and revises its analysis, checks claims against supplied sources, and presents only claims the fact checker marked supported with links to the actual source records.

## Architecture

```text
React browser
  -> FastAPI (signed browser-session bearer token)
  -> ChatService (session-scoped memory + request budget)
  -> Research -> Analysis -> Critic -> Defense -> Fact Checker -> Decision
  -> PostgreSQL conversation/stage records
  -> Chroma upsert (pending/failed/synced/excluded state in PostgreSQL)
  -> structured response with source-linked claims
```

The stages are sequential because each consumes preceding outputs. Research uses Tavily; Fact Checker makes one additional basic search with at most two results only if it finds a conflicting claim. The Decision Agent can select only IDs of supported findings; it does not generate replacement factual prose. No calibrated factual probability is reported. Evidence coverage is the share of checked findings judged supported, not a correctness probability.

## LLM Provider Configuration & Probe Evidence

- **Primary model:** `gemini-3.1-flash-lite` (`GEMINI_MODEL`)
- **Verified fallback order:** `gemini-2.5-flash` $\rightarrow$ `gemini-3.8-flash` (`GEMINI_FALLBACK_MODELS`) $\rightarrow$ optional Groq `openai/gpt-oss-120b` / `openai/gpt-oss-20b` (`GROQ_MODEL`, `GROQ_FALLBACK_MODELS`, skipped cleanly if `GROQ_API_KEY` is unset).
- **Live probe observations (configured `GEMINI_API_KEY`):**
  - `gemini-3.1-flash-lite`: passed basic generation (`200 OK`, `3113ms`), structured JSON (`200 OK`, `1341ms`), and Fact Checker batch (`200 OK`, `1579ms`, `3` findings).
  - `gemini-2.5-flash`: passed basic (`1236ms`), structured JSON (`978ms`), and Fact Checker batch (`2165ms`) in isolated probes, but hit `429 RESOURCE_EXHAUSTED` under burst load, so it is placed as first fallback rather than primary.
  - `gemini-3.8-flash`: listed in `models.list()`, but returned `503 UNAVAILABLE` and `504 DEADLINE_EXCEEDED` across probes; kept only as tertiary Gemini fallback behind cooldowns and the 3-failure circuit breaker.
  - `gemini-3.5-flash-lite`: passed basic text (`778ms`) but returned `400 INVALID_ARGUMENT` on structured JSON requests (`response_schema` + `thinking_budget=0`); excluded from the default fallback chain.
- **Groq status:** Optional integration (`groq` SDK, strict JSON schema adapter, and isolated quota accounting) is implemented and unit-tested, but **live Groq execution is unverified** because `GROQ_API_KEY` is not configured.
- **Documentation vs. API-key access:** Appearing in official documentation or `models.list()` does not guarantee free-tier quota, upstream availability, or structured-output compatibility on a given API key; all model selections above reflect measured account-specific probes.

## Requirements

- Python 3.10 or newer
- Node.js 18 or newer and npm
- PostgreSQL 14 or newer
- Gemini API key and Tavily API key
- Network access to the providers; the first Chroma embedding operation may download `all-MiniLM-L6-v2`

## Backend Setup (PowerShell)

```powershell
cd backend
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY`, `TAVILY_API_KEY`, and `DATABASE_URL` in `backend/.env`. Create the PostgreSQL database first; a URL looks like `postgresql+psycopg://user:password@localhost:5432/neuralyn`. Keep `.env` private.

Optional backend settings (defaults shown):

| Variable | Default | Purpose |
|---|---:|---|
| `FRONTEND_ORIGINS` | localhost ports 3000 | Comma-separated allowed browser origins. |
| `SESSION_SIGNING_KEY` | generated per process in development | HMAC key for session bearer tokens. Production requires a stable value of at least 32 characters. |
| `SESSION_TOKEN_TTL_SECONDS` | 2592000 | Token lifetime. |
| `REQUEST_DEADLINE_SECONDS` | 180 | Overall chat-pipeline budget. |
| `GEMINI_TIMEOUT_MS` | 25000 | Upper bound on one Gemini transport call. |
| `GEMINI_MAX_RETRIES` | 1 | Retries after the initial generation. |
| `TAVILY_TIMEOUT_SECONDS` | 15 | Search timeout, clipped to remaining request budget. |
| `CHAT_REQUESTS_PER_MINUTE` | 5 | Shared PostgreSQL chat limit per session; IP ceiling is four times this. |
| `MAX_REQUEST_BODY_BYTES` | 65536 | Maximum buffered request body size. |
| `CHROMA_PATH` | `data/chroma` | Persistent vector-store path. Production requires an absolute path on durable mounted storage. |
| `CHROMA_RELEVANCE_THRESHOLD` | 0.75 | Legacy L2-distance cutoff on normalized embeddings; not empirically calibrated. |
| `CHROMA_TOP_K` | 5 | Maximum memories included in one request. |
| `MEMORY_RETENTION_DAYS` | 365 | Session-memory retention window. |
| `ENVIRONMENT` | development | Set to `production` to require an explicit signing key. |

For stable local sessions, generate a key once from `backend/` and keep it in the ignored `.env` file. This writes the value without displaying it; do not put a real key in `.env.example` or source control:

```powershell
$bytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$sessionKey = [Convert]::ToBase64String($bytes)
Add-Content .env "SESSION_SIGNING_KEY=$sessionKey"
$rng.Dispose()
Remove-Variable sessionKey, bytes, rng
```

If `SESSION_SIGNING_KEY` is unset in development, a random process-local key is used and the API logs a warning that sessions expire on restart. In `ENVIRONMENT=production`, startup requires an explicit key and fails otherwise.

### Database migration

Run migrations before starting the API:

```powershell
alembic upgrade head
```

The versioned baseline adopts existing `conversations`/`agent_runs` tables instead of recreating them. Later additive revisions backfill old rows with the `legacy` session, default old agent statuses to `success`, add pipeline/evidence/Chroma fields, add shared rate-limit buckets, and assign conversations to session-scoped research projects. Existing conversations and agent runs are retained. Downgrading revision `0005_research_projects` removes project records and conversation project assignments while retaining conversations and agent runs; back up the database before downgrading a database containing user-created projects. To create a future revision, update the model, then run `alembic revision --autogenerate -m "describe change"` and review the generated operations before upgrade.

Start from `backend/`:

```powershell
uvicorn main:app --reload
```

Startup checks that the database is at the expected Alembic revision; it does not modify the schema.

## Frontend

In another terminal:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm start
```

The app is at `http://localhost:3000`; set `REACT_APP_API_URL` to change the default `http://localhost:8000`. Optional `REACT_APP_REQUEST_TIMEOUT_MS` defaults to 210000. Navigation uses URL hashes, e.g. `/#/analytics`.

## Session and Security Boundary

The server issues an HMAC-signed, expiring bearer token for a random session UUID. PostgreSQL and Chroma queries use the verified UUID from that token; a caller cannot choose another UUID by changing a request header. The token is stored in browser `localStorage`, so possession of the browser profile/token grants access to that local session. **This is not user authentication or a suitable public multi-user identity system.** There is no login, account ownership, or individual token revocation; rotating `SESSION_SIGNING_KEY` invalidates all tokens. Use HTTPS, a stable secret, and authenticated users before remote deployment. Production rate limits use atomic PostgreSQL fixed-window counters shared across workers and restarts; client-IP enforcement depends on configuring trusted reverse proxies correctly.

## Persistence and Memory

PostgreSQL is the source of truth for conversations, agent outputs/statuses, pipeline duration, evidence counts, and Chroma sync state. Chroma is a separate semantic index. A failed index is marked `failed` and can be retried using `POST /chat/sync/retry`; intentional memory deletion is marked `excluded` and is not retried. Deterministic memory IDs make retries idempotent. These stores are not atomic; monitor `/chat/sync/status` and run retries as needed. Old Chroma records without a verified session ID are not returned.

Memory is historical context only, never research evidence. Claims in final answers link only to normalized sources returned by Research and accepted by Fact Checker. The model judges evidence relationships; that judgment can still be wrong, so important claims should be checked at the source.

## API

- `POST /chat/session`: issue a bearer session token.
- `POST /chat/`: run the research pipeline; requires `Authorization: Bearer …` and JSON `{"query":"..."}`.
- `GET /chat/history?limit=50&offset=0`, `GET /chat/history/{id}`, `DELETE /chat/history/{id}`: session history/detail/delete.
- `GET /projects`, `POST /projects`, `GET /projects/{id}`, `DELETE /projects/{id}`: session-scoped project management. Existing conversations are reassigned to General Research when their project is deleted; General Research cannot be deleted.
- `POST /chat/` accepts optional `project_id`, `depth` (`fast` or `deep`, mapped to Tavily basic or advanced search), and a `domain_focus` list of host names that restricts its single Tavily search. Omitted project IDs use General Research.
- `GET /chat/history?limit=50&offset=0&project_id=1`: optional `project_id` filters session history.
- `GET /chat/analytics?project_id=1`: actual average full-pipeline duration, per-agent duration/status totals, and evidence counts; `project_id` scopes totals.
- `GET /chat/memories`, `DELETE /chat/memories/{memory_id}`: session memory management.
- `GET /chat/sync/status`, `POST /chat/sync/retry`: inspect/retry SQL-to-Chroma synchronization.
- `GET /health`: process liveness. `GET /ready`: database migration readiness.

Interactive API docs are at `http://localhost:8000/docs` in development (disabled automatically when `ENVIRONMENT=production`).

## Production Deployment (Vercel + Render)

- **Production branch policy:** Keep `production` (or protected `main`) as the live deployment baseline and develop new work on feature/staging branches before merging into production.
- **Backend on Render (Root Directory: `backend`):**
  - Build command: `pip install -r requirements.txt`
  - Start command: `bash start.sh` (runs `alembic upgrade head`, then starts `uvicorn main:app --host 0.0.0.0 --port $PORT`)
  - Health checks: `/health` (liveness) and `/ready` (schema readiness)
  - Required env vars: `ENVIRONMENT=production`, `DATABASE_URL` (PostgreSQL), `GEMINI_API_KEY`, `TAVILY_API_KEY`, `FRONTEND_ORIGINS` (exact Vercel origin), `SESSION_SIGNING_KEY` ($\ge 32$ chars), plus ChromaDB persistence (`CHROMA_PATH` on a mounted Render Persistent Disk e.g. `/var/data/chroma`, or Chroma Cloud `CHROMA_API_KEY`, `CHROMA_TENANT`, `CHROMA_DATABASE`, or `CHROMA_SERVER_HOST`).
- **Frontend on Vercel (Root Directory: `frontend`):**
  - Install: `npm ci`, Build: `npm run build`, Output: `build` (`vercel.json` provides SPA rewrites).
  - Required env vars: `REACT_APP_API_URL` set to the deployed Render backend origin (`https://...onrender.com`).
- **Redeployment & Rollback:** Merge verified changes into the production branch (or promote a specific commit/tag in Render & Vercel), verify `/health`, `/ready`, and live queries, or roll back via Render/Vercel deployment history to the tagged baseline commit.

## Tests and Build

```powershell
cd backend
python -m pytest -q
```

```powershell
cd frontend
npm test -- --watchAll=false --runInBand
npm run build
```

Backend unit/API tests use SQLite and mocks; migration tests use a disposable SQLite file. Chroma integration tests use a temporary local collection. None require paid Gemini/Tavily calls.

## Known Limitations

- Fact-check findings and evidence coverage are model judgments, not formal proof or calibrated accuracy.
- Only conflicting findings trigger targeted follow-up search; unsupported/uncertain findings remain unverified.
- PostgreSQL and Chroma require explicit sync monitoring/retries.
- Session bearer tokens are possession-based local credentials, not accounts; there is no individual revocation or user identity.
- Full paid-provider chat behavior and production deployment have not been certified by tests.