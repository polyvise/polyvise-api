# Polyvise API

The Polyvise deliberation engine as an HTTP service: a Python port of
[`@polyvise/core`](https://github.com/polyvise/polyvise-core) (v0.4.2-preview.4)
served with FastAPI and Pydantic.

It runs the same three deliberation modes — **Hybrid Council** debates,
**consensus** panels and **advisory** panels — with the same prompts, retry
budgets, deterministic fallbacks, placeholder reporting and durable
checkpoints as the TypeScript library. JSON uses the library's camelCase field
names, so a stored `DebateRun`, `RunEnvelope` or `RunCheckpoint` is
interchangeable between the two implementations.

```
src/polyvise_api/
  core/   framework-neutral engine (no HTTP): types, schemas, topic framing,
          config, model catalog, LLM + evidence providers, run machinery,
          checkpoints, the three engines, dispatch, publishing manifests
  api/    FastAPI app, request models, provider composition, run orchestration
tests/    ports of every core test file + API tests for consumer features
```

## Quick start

```bash
uv sync
uv run uvicorn polyvise_api.main:app --reload     # http://localhost:8000/docs
uv run pytest
uv run ruff check src tests
```

With no keys configured the engine uses the deterministic mock LLM and mock
evidence, exactly like the TS library's development default.

```bash
curl -s localhost:8000/v1/runs -H 'content-type: application/json' \
  -d '{"request": {"subject": "Should schools have longer recess?", "councilSize": "duo"}}'
```

## Endpoints

All `/v1` routes require an API key when `POLYVISE_API_KEYS` is set
(`Authorization: Bearer <key>` or `X-API-Key`). Interactive docs: `/docs`.

| Endpoint | What it does | Replaces (TS) |
| --- | --- | --- |
| `POST /v1/runs` | Run any mode to completion; returns `{debateId, framed, run, checkpoint}`. Failure → `502 {error, failure}` with a resumable checkpoint. | `runHybridCouncilDebate`, `runConsensus`, `runAdvisoryPanel` |
| `POST /v1/runs/stream` | Same, as server-sent events: every live event, optional `checkpoint` events, then `result` + `complete` or `failure` + `error`. | `emit` / `onCheckpoint` callbacks |
| `POST /v1/jobs` | Start a run in the background (`202`). | apps' `startDebate` |
| `GET /v1/jobs/{id}/events` | SSE: replays the current attempt, then streams live; `closed` when done. Each event has an id (`<attempt>:<n>`); send the last one seen as `Last-Event-ID` (or `?after=`) to resume after a dropped connection. | apps' event bus + `/events` route |
| `GET /v1/jobs/{id}` · `/checkpoint` | Status, finished run, failure; the private checkpoint. | — |
| `POST /v1/jobs/{id}/resume` | Resume a failed run from its checkpoint; stale `attempt` → `409`. | debatefrog `retryDebate` |
| `POST /v1/generate` | One structured model call (optionally `validateWith` a schema, with repair). | `provider.generateStructured`, `generateStructured` |
| `POST /v1/lab` | Ask up to 3 models the same question, no fallbacks. | polyvise-ai `runModelLab` |
| `POST /v1/followups` | Answer a follow-up, falling back to the app's own answer. | apps' `answerFollowup` |
| `POST /v1/frame` | Classify and frame a subject. | `frameDebateRequest` |
| `POST /v1/records` · `POST /v1/feedback` | Seed `DebateRecord` / validated `UserFeedback` to persist. | apps' `buildSeedRecord` / `submitFeedback` |
| `GET /v1/schemas` · `/{name}` · `POST /{name}/validate` | Every contract as JSON Schema, plus validation. | zod schemas |
| `GET /v1/config` · `/v1/model-options` · `/v1/models` · `/v1/models/{id}` | Runtime config, roster, provider key presence, model options and catalog. | `loadDebateRuntimeConfig`, `modelOptionsFromConfig`, catalog |
| `POST /v1/runs/envelope` · `/flatten` | `toRunEnvelope` / `toDebateRun`. | dispatch helpers |
| `POST /v1/routing` | The model slot (`yes`/`no`/`quick`/`deep`/`judge`) and model that serve each role. | `provider.modelForRole` |
| `GET /v1/product-notes` · `/v1/workflow` · publishing routes | `productNotes`, workflow steps, daily publish manifests. | — |

### Run request

```jsonc
{
  "request": { "subject": "…", "mode": "hybrid_council", "councilSize": "duo", "models": { "judge": "openai/gpt-4.1" } },
  "debateId": "debate_123",            // optional; generated if absent
  "options": {
    "streamTurns": true,               // one `turns` event per speaker batch
    "checkpoint": { … },               // resume a failed attempt
    "includeCheckpoints": false,       // stream `checkpoint` events (SSE only)
    "envelope": false,                 // hybrid council as RunEnvelope instead of DebateRun
    "config": { "llmMaxTokens": 8192, "useStrictJsonSchema": true },   // any DebateRuntimeConfig subset
    "provider": { "routing": …, "promptPolicy": …, "callback": … }
  }
}
```

Config is layered: environment → `options.config` → the request's model slots →
(outside production) `devOptions.liveApis`, which switches to Tavily, live LLM
calls and no fallbacks — the behaviour both apps implement today.

### Provider options (what apps used to inject in-process)

TypeScript apps pass their own `LlmProvider` objects. Over HTTP the same seams
are data:

* **`routing`** — per-role model choice. Debatefrog's per-round models:
  ```json
  { "rules": [
      { "contains": ["judge", "summary", "scorecard"], "model": "openai/gpt-4.1" },
      { "contains": ["cross-examination"], "model": "openai/gpt-4o-mini" },
      { "contains": ["rebuttal"], "model": "openai/gpt-4.1" },
      { "contains": ["closing"], "model": "openai/gpt-4.1" } ],
    "defaultModel": "openai/gpt-4o-mini" }
  ```
* **`promptPolicy`** — additions applied to every prompt. Polyvise's
  `withPolyviseTerminology` is `{"fields": {"polyviseParticipantNaming": "…", "responseLengthGuidance": "…"}}`
  (merged into JSON prompts, appended to text prompts). Debatefrog's audience
  rules use `removeRulesStartingWith`, `appendRules`, `rulesBySchema` and
  `rulesByRound`.
* **`callback`** — `{"url": "https://app.internal/llm", "headers": {…}}`. Each
  model call is POSTed to the app as an `LlmRequest`; it answers
  `{"data", "snapshot"}` or a non-2xx `{"error", "snapshot"?}`. This keeps
  product logic that is not data — e.g. Debatefrog's semantic output checks and
  rewrites — in the app. Hosts must be listed in `POLYVISE_API_CALLBACK_HOSTS`.

## Environment

The engine reads the same variables as `@polyvise/core`:
`POLYVISE_QUICK_MODEL`, `POLYVISE_DEEP_MODEL`, `POLYVISE_YES_MODEL`,
`POLYVISE_NO_MODEL`, `POLYVISE_JUDGE_MODEL`, `POLYVISE_MAX_ROUNDS`,
`POLYVISE_LLM_TIMEOUT_MS`, `POLYVISE_LLM_MAX_TOKENS`,
`POLYVISE_LLM_MAX_ATTEMPTS`, `POLYVISE_API_RETRY_BASE_DELAY_MS`,
`POLYVISE_EVIDENCE_PROVIDER`, `POLYVISE_ENABLE_MOCK_LLM`,
`POLYVISE_ALLOW_DETERMINISTIC_FALLBACKS`, `POLYVISE_USE_STRICT_JSON_SCHEMA`,
`POLYVISE_OPENROUTER_MODEL_OPTIONS`, `OPENROUTER_API_KEY`,
`BRAVE_SEARCH_API_KEY`, `TAVILY_API_KEY`. Production is `NODE_ENV=production`
or `POLYVISE_ENV=production` (mock LLM and fallbacks are then off).

Service settings: client keys as `POLYVISE_API_KEY_<CLIENT>` (one variable per
app) and/or `POLYVISE_API_KEYS` (comma-separated). In production at least one
key is required (unless `POLYVISE_API_ALLOW_ANONYMOUS=true`) and every key must
be 32+ characters. Also `POLYVISE_API_CALLBACK_HOSTS`,
`POLYVISE_API_JOB_TTL_SECONDS` (default 3600), `POLYVISE_API_HEARTBEAT_SECONDS`
(15), `POLYVISE_API_LAB_MAX_MODELS` (3). See `.env.example`.

## Deployment

`.github/workflows/deploy.yml` runs on every push to `main`, the same way as the
polyvise-ai and debatefrog deploys: lint, test, build, push to
`us-central1-docker.pkg.dev/websites-prod-496602/polyvise/polyvise-api`, and
`gcloud run deploy polyvise-api` in `us-central1`.

### Secrets (Google Secret Manager, project `websites-prod-496602`)

| Secret | Status | Mounted in polyvise-api as | Also mounted in |
| --- | --- | --- | --- |
| `polyvise-openrouter-api-key` | existing, shared | `OPENROUTER_API_KEY` | polyvise-ai |
| `polyvise-tavily-api-key` | existing, shared | `TAVILY_API_KEY` | polyvise-ai |
| `polyvise-api-key-polyvise-ai` | created | `POLYVISE_API_KEY_POLYVISE_AI` | polyvise-ai as `POLYVISE_API_KEY` |
| `polyvise-api-key-debatefrog` | created | `POLYVISE_API_KEY_DEBATEFROG` | debatefrog as `POLYVISE_API_KEY` |

Rotate a client key by adding a new secret version, then redeploying both the
API and that app (Cloud Run resolves `:latest` when a revision is created).

### One-time setup (done)

* Workload Identity provider `polyvise-api-main` in the `github-actions` pool
  trusts `polyvise/polyvise-api` on `refs/heads/main`.
* The Cloud Run runtime service account has `roles/secretmanager.secretAccessor`
  on both client key secrets.
* `api.polyvise.ai` is a Cloud Run domain mapping to `polyvise-api`, with a
  DNS-only `CNAME api -> ghs.googlehosted.com` in the polyvise.ai Cloudflare
  zone (same as `www.polyvise.ai`).

## Clients

[polyvise-ai](https://github.com/polyvise/polyvise-ai) no longer bundles
`@polyvise/core`; it runs everything through this service: `/v1/records` +
`/v1/jobs` to start a run, `/v1/jobs/{id}/events` (with `Last-Event-ID`) to
follow it, `/v1/jobs/{id}` for the outcome, `/v1/followups`, `/v1/lab`,
`/v1/config`, `/v1/models` and `/health`. Its terminology rule and word limits
arrive as `options.provider.promptPolicy`. Its test fixtures are recorded from
this service in mock mode, including `/v1/routing` for the model controls.

[debatefrog](https://github.com/polyvise/debatefrog) does the same. It sends its
per-round models as `options.provider.routing`, its audience rules as
`promptPolicy`, and names `https://debatefrog.com/api/llm` as the `callback`, so
each model call returns to the app, which makes it through `/v1/generate`,
checks the answer (`/v1/schemas/{name}/validate` plus its own evidence and
reading-level rules) and repairs it once. The deploy lists its hosts in
`POLYVISE_API_CALLBACK_HOSTS`. It saves `/v1/jobs/{id}/checkpoint` as a run
progresses, so a retry can restart a job this service no longer holds.

## Behaviour notes

* **Checkpoints are server-owned.** Pass them only between trusted servers;
  never accept one from an end user. Job status responses omit the checkpoint;
  fetch it explicitly from `/v1/jobs/{id}/checkpoint`.
* **Jobs live in process memory.** Run one worker (or sticky routing) for the
  `/v1/jobs` routes, and persist what you need from `GET /v1/jobs/{id}`. The
  stateless `/v1/runs` routes scale horizontally.
* **`complete` arrives after the run is assembled**, so a client that stops
  listening at `complete` can already fetch the finished run.
* **Output-budget growth** follows core 0.4.2: `max_tokens` doubles only after a
  truncated response. The published 0.4.1 package that polyvise-ai used to pin
  (with a local patch) doubled it on every retry; `tests/test_provider_budget.py`
  keeps that app's former `provider-recovery` cases against the current rule.
