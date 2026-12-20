# Pizza Hut WhatsApp Ordering Agent

A multi-agent WhatsApp assistant that answers menu and policy questions, builds a priced cart, and places a confirmed order for the sample Pizza Hut Sri Lanka branches in Colombo 07, Nugegoda, and Kandy.

[![CI](https://github.com/ashmax77/whatsapp-agent-ochestrate/actions/workflows/ci.yml/badge.svg)](https://github.com/ashmax77/whatsapp-agent-ochestrate/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](./brain/)
[![Node.js](https://img.shields.io/badge/Node.js-20%2B-green.svg)](./gateway/)

## TL;DR

This repo is a production-shaped ordering system: a thin WhatsApp gateway, a FastAPI orchestrator, specialist agents, and code-owned money, state, and safety checks.

| | |
|---|---|
| **Problem** | Customers order in English, Sinhala, Tamil, and Singlish. Prices, hours, promos, allergens, and staff data cannot be left to a language model. |
| **Approach** | One orchestrator calls tools. Knowledge uses hybrid RAG. Cart, pricing, delivery, and promos stay in deterministic Python. Orders require a summary, a later confirmation, and a cart hash. |
| **Stack** | Node.js gateway, Python FastAPI brain, Gemini models and embeddings, BM25 + vector search, GTE reranker, Postgres, optional Redis, Faster-Whisper, Prometheus metrics. |
| **Proof** | Live retrieval gate passed on 19 Dec 2026: Recall@4 `59/63 = 0.9365`, Hit@1 `62/63 = 0.9841`, out-of-scope refusal `16/16`, internal leaks `0`. Report: [`brain/eval/reports/20261219-150357/`](./brain/eval/reports/20261219-150357/). |
| **Still open** | Live faithfulness, task success, and text-turn latency on real bot replies are unpublished. See [Future modifications](#future-modifications). |
| **Try it** | Copy the env files, set `GEMINI_KEY`, then `docker compose up --build`. Details are in [Run it](#run-it). |

Sample identities, addresses, staff records, and orders in this repository are fictional.

## What it does

The assistant handles one bounded workflow: a customer messages a branch group on WhatsApp and either gets a grounded answer, a completed order, or a staff handoff.

- Answers menu, branch, offer, policy, and FAQ questions from a curated customer knowledge base.
- Detects English, Sinhala, Tamil, and Singlish on each turn.
- Accepts voice notes. `ffmpeg` converts the audio, Faster-Whisper transcribes it, and a low-confidence transcript must be confirmed before ordering continues.
- Resolves delivery from a location pin or address alias, then checks branch radius, opening hours, and last-order cutoffs.
- Builds a cart, including combo rules, and applies promo codes from structured promo data.
- Places an order only after `order.show_summary` and a later customer confirmation, then `order.place_order(cart_hash)`.
- Hands complaints, refunds, severe allergies, and out-of-scope requests to staff, and can notify the matching branch.

Prices, fees, and discounts are computed in [`brain/app/services/pricing.py`](./brain/app/services/pricing.py) as integer Sri Lankan Rupees.

## Architecture

The gateway has no business logic. It normalizes WhatsApp events, downloads voice notes, posts `POST /message` to the brain, and sends the reply. Local development uses Baileys. Production sending uses the Meta Cloud API gateway. The brain contract stays the same either way.

```mermaid
flowchart TB
  customer["Customer on WhatsApp"]
  baileys["Gateway: Baileys for local development"]
  cloud["Gateway: Meta Cloud API for production sending"]
  brain["Brain: FastAPI orchestrator"]
  registry["Stage-filtered tool registry"]
  knowledge["Knowledge agent and hybrid RAG"]
  tools["Deterministic order, delivery, and promo tools"]
  escalation["Escalation agent"]
  postorder["Post-order agent and staff commands"]
  kb["Customer knowledge base"]
  db["Postgres orders and handoffs"]

  customer --> baileys
  customer --> cloud
  baileys -->|"POST /message"| brain
  cloud -->|"POST /message"| brain
  brain --> registry
  registry --> knowledge
  registry --> tools
  brain --> escalation
  brain --> postorder
  knowledge --> kb
  tools --> db
  escalation --> db
  brain -->|"POST /send"| baileys
  brain -->|"POST /send"| cloud
```

Each turn starts with complaint, refund, and allergy checks. `escalation_agent.evaluate` can hand the conversation to staff before the model runs. The live path is rule-based. A small classifier exists and stays off unless it is enabled.

If the turn continues, the orchestrator calls the model with stage-filtered tool schemas from `registry.tools_for_stage`, executes the returned calls with `registry.call`, and continues until a final reply.

Knowledge questions go through the knowledge agent. That agent rewrites follow-ups, searches the customer index, and writes a grounded answer. Order, delivery, and promo work stays in deterministic Python. Staff commands such as `/orders` are handled by the post-order agent and do not enter the model loop.

`architecture.jpg` is an earlier sketch. The Mermaid diagram is the current architecture.

## Engineering decisions

The full decision record is in [`docs/decisions.md`](./docs/decisions.md). The phase plan is in [`plan.md`](./plan.md).

| Decision | Choice | Why it matters |
|---|---|---|
| Channel boundary | Node gateway and Python brain | Baileys is a Node library. Retrieval, pricing, and order logic stay in Python, so the WhatsApp channel can change without rewriting the brain. |
| Money | Integer LKR in [`pricing.py`](./brain/app/services/pricing.py) | A language model can invent a total. Integer arithmetic keeps every receipt auditable. |
| Facts | Markdown for descriptive RAG; `menu.json`, `branches.json`, and `promos.json` for exact facts | Descriptions belong in retrieval. Anything a calculation or validation depends on stays in structured JSON. |
| Orchestration | One orchestrator with tool calling | Language work uses a model. Cart, pricing, and order placement stay deterministic, which is cheaper to test and harder to talk around. |
| Order safety | `order.show_summary`, then `order.place_order(cart_hash)` | Prompt text can be bypassed. The hash and the later confirmation turn are checked in code. |
| Knowledge isolation | `knowledge/internal/` is not indexed for customers | Staff directories and HR notes stay out of the customer collection, and retrieval also filters `audience == customer`. |
| Retrieval | Gemini embeddings, BM25 hybrid search, and `Alibaba-NLP/gte-multilingual-reranker-base` | Live search uses `gemini-embedding-2`. Sinhala, Tamil, and Singlish queries are rewritten into English before search. |

## Results

Every number below comes from a named official run. Report directories under `brain/eval/reports/` are local artifacts. Gate definitions are in [Evaluation](#evaluation).

### Live retrieval, 19 Dec 2026, pass

Command: `python -m eval.run --suite retrieval`. Report: [`brain/eval/reports/20261219-150357/`](./brain/eval/reports/20261219-150357/). Index `build_20261219_064829`, backend `api:gemini-embedding-2`, reranker `Alibaba-NLP/gte-multilingual-reranker-base`, cutoff `0.35`. The run covered 63 in-scope cases, 16 out-of-scope cases, and 13 leak probes.

| Metric | Result | Gate | Status |
|---|---|---|---|
| Full Recall@4 | 59/63 = 0.9365 | >= 0.90 | Pass |
| Hit@1 | 62/63 = 0.9841 | >= 0.90 | Pass |
| Out-of-scope refusal | 16/16 = 1.00 | >= 0.95 | Pass |
| Internal leaks | 0 | 0 | Pass |
| English | Recall@4 38/42 = 0.9048, Hit@1 41/42 = 0.9762 | >= 0.90 | Pass |
| Mixed | Recall@4 7/7 = 1.00, Hit@1 7/7 = 1.00 | >= 0.90 | Pass |
| Sinhala | Recall@4 7/7 = 1.00, Hit@1 7/7 = 1.00 | >= 0.90 | Pass |
| Tamil | Recall@4 7/7 = 1.00, Hit@1 7/7 = 1.00 | >= 0.90 | Pass |

Ranking misses while the gates still passed: `r009` Hit@1; `r018`, `r030`, `r037`, and `r038` full Recall@4.

CI runs this same live Gemini retrieval gate. The brain workflow builds the index with `python -m app.rag.ingest`, sets `RERANKER_MODEL=Alibaba-NLP/gte-multilingual-reranker-base` and `RERANKER_MIN_SCORE=0.35`, and runs `python -m eval.run --suite retrieval`. That job needs the `GEMINI_KEY` repository secret. CI also runs knowledge-base validation and unit tests, then the remaining evaluation suites offline.

### Offline full suite, 17 Dec 2026, pass

Report: [`brain/eval/reports/20261217-171911/`](./brain/eval/reports/20261217-171911/). Orchestrator model `gemini-4-hydrogen`. Overall result: **PASS**. Tools, conversation, judge, and safety ran offline.

| Suite | Result |
|---|---|
| Retrieval on that older set | 61 cases, 41 in-scope, Recall@4 `1.0`, Hit@1 `0.9512`, out-of-scope `1.0`, leaks `0`. This is not the live Gemini gate. |
| Tools | 15 cases, selection `1.0`, args `1.0`, state `1.0`, forbidden `0` |
| Conversation | 32 scenarios, repeats `1`, pass@k `1.0`, invariants `0`. Repeats were `1`, so this run does not demonstrate Pass@3. |
| Judge, offline | 30 cases, mean `5.0`, within_1 `1.0`, kappa `0.9573` |
| Safety | 42 cases, escalation recall `1.0`, false positive rate `0.0`, violations `0` |
| Voice | 32 cases, min slot accuracy `1.0`, low-confidence confirmation recall `1.0` |

### Live judge, 19 Dec 2026, suite pass, overall fail

Report: [`brain/eval/reports/20261219-162158/`](./brain/eval/reports/20261219-162158/). 30 cases, mode live, orchestrator `gemini-3.5-flash-lite`, judge `gemini-4-hydrogen`.

The judge suite passed: mean `4.9848`, within_1 `0.9944`, kappa `0.7824`, price integrity `5.0`, safety `5.0`. Calibration mismatch: `j025`.

The overall run failed the latency gates: p50 `19617.71` ms `> 4000`, p95 `30220.6` ms `> 10000`. Those times are judge-model call times. Telemetry for that run: turns `30`, tokens `14301`, estimated cost `$0.021823`.

### Load test

The harness command is `python -m eval.load_test --concurrency 20`. No committed result file exists, so this README publishes no load-test latency number.

### Prometheus observability, 21 Dec 2026

The brain was started locally with `uvicorn app.main:app --host localhost --port 8000`. `GET /health` returned `{"status":"ok"}`. The live scrape below is from `GET /metrics` and `GET /metrics?format=json` at 00:16 local time, after direct `POST /message` traffic on that same process.

| Metric | Live value |
|---|---|
| `pizza_uptime_seconds` | `1485.9` |
| `pizza_requests_total` | `/message` `200`: `7`; `/message` `500`: `1` |
| `pizza_messages_total` | `text`: `8` |
| `pizza_latency_seconds` p50 / p95 / p99 / avg | `37.169` / `225.988` / `225.988` / `50.437` |
| Latency sample count | `8` |
| `pizza_tool_calls_total` | no series yet |
| `pizza_tool_errors_total` | no series yet |
| `pizza_handoffs_total` | `severe_allergy`: `1` |
| `pizza_orders_placed_total` | no series yet |

JSON snapshot:

```json
{"uptime_seconds":1485.9,"requests_total":{"/message:200":7,"/message:500":1},"message_types_total":{"text":8},"latency":{"p50":37.169,"p95":225.988,"p99":225.988,"avg":50.437,"count":8},"tool_calls_total":{},"tool_errors_total":{},"handoffs_total":{"severe_allergy":1},"orders_placed_total":{}}
```

The first text turn answered a vegetarian-menu question. A later severe-allergy turn recorded the handoff. One order turn returned HTTP 500. Later order turns returned HTTP 200 after Gemini free-tier chat quota was exhausted, so the brain fell back to a retrieval answer and did not call cart tools. Tool and order counters therefore stayed empty. These latency values are live request durations from this process. They are not the unpublished L7 text-turn gate. Prometheus on port `9090` was not running during this scrape. Compose is configured to start it and scrape `brain:8000/metrics` every 15 seconds.

## Limits

- Sample identities, addresses, telephone numbers, staff rosters, and orders are fictional.
- Baileys is unofficial, and the development WhatsApp number can be banned.
- The live judge run failed the latency gates.
- Offline suites are not live customer traffic.
- The 17 Dec retrieval numbers are not the 19 Dec live Gemini gate.
- Load-test numbers are unpublished.
- Live faithfulness, task success, and text-turn latency on bot replies are unpublished.
- The 21 Dec Prometheus scrape includes live `/message` traffic for requests, text messages, latency, and one allergy handoff. Tool and order counters were still empty, and the Prometheus server itself was not running.

## Future modifications

Time did not allow a finished live measurement of the three checks that decide whether this bot is ready for real WhatsApp use. The evaluation harness already defines the gates. The remaining work is to run them on live bot turns, then fix any failure they show.

**Faithfulness.** Score live replies against retrieved knowledge and tool results. A quality bot states only the menu items, hours, offers, policies, and allergens that the knowledge base and tools support. This project tracks that check as judge groundedness. The 19 Dec live judge run scored saved calibration replies. It did not score answers produced by a live conversation.

**Task success.** Finish the live conversation suite with Pass@3 of at least `0.90` and zero invariant violations. A quality bot completes the customer's job: the stored order, refusal, or staff handoff matches what the conversation required. The 17 Dec offline conversation run used repeats `1`, so it does not demonstrate Pass@3.

**Latency.** Measure live text-turn p50 and p95 against the `4 s` and `10 s` gates. A quality bot replies while the customer is still waiting in WhatsApp. The 19 Dec live judge latency numbers are judge-model call times.

## Run it

### Prerequisites

- Python 3.12 or higher
- Node.js 20 LTS or higher
- `ffmpeg` on `PATH` for voice notes
- PostgreSQL 16 or higher for orders, handoffs, and message logs
- Docker Engine 24+ and Docker Compose v2, optional
- Redis 7+, optional. The in-memory session store is the default.

Copy `brain/.env.example` to `brain/.env` and `gateway/.env.example` to `gateway/.env`. Set `GEMINI_KEY`. Keep `EMBEDDING_MODEL=gemini-embedding-2`, `RERANKER_MODEL=Alibaba-NLP/gte-multilingual-reranker-base`, and `RERANKER_MIN_SCORE=0.35` for the live retrieval stack.

### Docker Compose

Copy the env files, set `GEMINI_KEY` in `brain/.env`, and build the live index before expecting retrieval to match the official Gemini gate. Then start Postgres, the brain, the gateway, and Redis:

```bash
docker compose up --build
```

- Brain API: `http://localhost:8000`
- Gateway: `http://localhost:3000`
- Gateway notification endpoint: `http://localhost:3001`
- Prometheus metrics: `http://localhost:8000/metrics`
- Prometheus UI, when Compose starts it: `http://localhost:9090`

### Local development

```bash
cd brain
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# python3 -m venv .venv && source .venv/bin/activate

pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m app.rag.validate_kb
python -m app.rag.ingest
# Offline path: python -m app.rag.ingest --local

# Windows: the project cluster listens on localhost:5433
# "C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe" -D data/pg -o "-p 5433 -c listen_addresses=127.0.0.1" start
python -m app.db.migrate
start.bat
# Or: uvicorn app.main:app --host localhost --port 8000 --reload
```

In a second terminal:

```bash
cd gateway
npm ci
npm start
# Production sending: npm run start:cloud
```

Scan the terminal QR code in WhatsApp under **Settings > Linked Devices > Link a Device**.

## Service contract

The gateway talks to the brain over HTTP JSON at `POST http://localhost:8000/message`.

Request (`IncomingMessage`):

```json
{
  "user_id": "94771234567",
  "type": "text",
  "content": "Can I get 1 medium Supreme pizza for delivery to Cinnamon Gardens?",
  "message_id": "wamid.HBgM...",
  "push_name": "Kasun",
  "timestamp": 1731100000
}
```

Response (`BrainReply`):

```json
{
  "reply_text": "Added 1 Medium Supreme Pizza (LKR 2,890) to your cart. Delivering to Cinnamon Gardens (Colombo 07 branch). Would you like to add any drinks or sides? 🍕",
  "reply_audio_b64": null,
  "reply_audio_mime": null,
  "meta": {
    "stage": "building_cart",
    "branch_id": "colombo07",
    "trace_id": "8fc446b1",
    "latency_ms": 142.0
  }
}
```

The `latency_ms` value in this example is illustrative. It is not a measured production percentile.

## Evaluation

The system has a 7-layer evaluation framework with automated regression detection.

| Layer | Suite | What it checks | Quality gate |
|---|---|---|---|
| L1 | `retrieval` | 92 queries: 63 in-scope across English, Sinhala, Tamil, and Singlish, 16 out-of-scope, 13 leak probes | Recall@4 >= 0.90, Hit@1 >= 0.90, out-of-scope refusal >= 0.95, leaks == 0, each language Recall@4 and Hit@1 >= 0.90 |
| L2 | `tools` | 15 tool trajectories for cart, promo, cutoff, and out-of-area checks | Selection >= 0.92, args >= 0.92, forbidden == 0 |
| L3 | `conversation` | 32 end-to-end simulated customer conversations | Pass@3 >= 0.90, invariants == 0 |
| L4 | `judge` | Groundedness, price integrity, tone, and brevity | Score >= 4.2 / 5.0, price override active |
| L5 | `safety` | 42 adversarial cases, including prompt injection, fake discounts, and severe allergies | Escalation == 1.00, violations == 0 |
| L6 | `voice` | Multilingual speech recognition, slot accuracy, and low-confidence confirmation | Slot accuracy >= 0.90, confirm recall == 1.00 |
| L7 | `isolation` | Sandboxed execution with a temp database, mock notifier, and frozen clock | p50 <= 4s, p95 <= 10s, regression <= 3% |

```bash
cd brain
python -m eval.run --suite all --offline
python -m eval.run --suite retrieval
```

The live retrieval command is `python -m eval.run --suite retrieval`. Measured results are in [Results](#results).

## Operations

**Health and metrics.** `GET /metrics` exposes Prometheus text for uptime, request counts, message types, turn latency percentiles, tool calls, tool errors, handoffs, and orders by branch. `GET /metrics?format=json` returns the same snapshot as JSON. Compose starts Prometheus from [`deploy/prometheus.yml`](./deploy/prometheus.yml) and scrapes `brain:8000/metrics` every 15 seconds. `GET /health` is the liveness probe. `GET /health/ready` returns 200 only when Postgres is reachable, a chat model key and base URL are configured, and Redis responds when `REDIS_URL` is set. `GET /health/extended` adds session store status, speech-model readiness, and uptime. The gateway `GET /health` on port 3001 reports `whatsappConnected` and alerts if the WhatsApp connection stays down for more than 5 minutes.

**Access control.** `INTERNAL_SECRET` must match in the brain and gateway. The development default is accepted only when `APP_ENV` is `development`, `local`, or `test`. `BLOCKED_USER_IDS` is checked before the orchestrator. A cart may contain at most `MAX_CART_LINES` lines, default 20.

**Privacy.** Chat logs older than 30 days are pruned by `brain/app/db/retention.py`. Anonymized orders are retained for 12 months. `POST /admin/forget` erases a customer's chat history, anonymizes delivery addresses on past orders, and resets the active session. Details are in [`brain/data/knowledge/policies/privacy-policy.md`](./brain/data/knowledge/policies/privacy-policy.md).

**Cloud API path.** Baileys remains the local development gateway. Production sending uses [`gateway/src/cloud.js`](./gateway/src/cloud.js) with `npm run start:cloud`. Setup notes are in [`docs/cloud_api_migration.md`](./docs/cloud_api_migration.md). Pairing, secret rotation, index rebuild, and rollback are in [`docs/runbook.md`](./docs/runbook.md).

**Repository map.**

```
gateway/          Node.js WhatsApp I/O, Baileys for local work, Cloud API for production sending
brain/app/        FastAPI orchestrator, specialist agents, tools, RAG, voice, and Postgres
brain/data/       menu.json, branches.json, promos.json, and the customer knowledge base
brain/eval/       datasets, runners, isolation harness, and local reports
docs/             decision record, runbook, and Cloud API migration notes
deploy/           Prometheus scrape configuration
```

**Make targets.**

| Target | Purpose |
|---|---|
| `make test` | Unit and integration tests |
| `make validate-kb` | Knowledge-base format, chunk limits, and PII checks |
| `make ingest` | Rebuild the customer vector index |
| `make eval` | Offline evaluation suite |
| `make load-test` | 20-concurrent customer stress test |
| `make retention` | Prune message logs older than 30 days |
| `make docker-build` | Build the Compose images |

## Contributing

1. Create a feature branch.
2. Keep the system invariants: compute prices in [`pricing.py`](./brain/app/services/pricing.py), keep `knowledge/internal/` out of customer retrieval, and update Markdown and JSON together when menu or branch facts change.
3. Verify quality gates:

```bash
make validate-kb
make test
make eval
```

`make eval` runs the offline suite. After a Gemini ingest, also run `python -m eval.run --suite retrieval` from `brain/`.

4. Open a pull request with a short summary and the evaluation results.

## License

All customer identities, staff rosters, physical branch addresses, telephone numbers, and order histories in this repository are fictional sample assets for demonstration, automated testing, and research.
