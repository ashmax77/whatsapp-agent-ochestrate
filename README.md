# Pizza Hut WhatsApp Multi-Agent Ordering System

[![CI](https://github.com/ashmax77/whatsapp-agent-ochestrate/actions/workflows/ci.yml/badge.svg)](https://github.com/ashmax77/whatsapp-agent-ochestrate/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](./brain/)
[![Node Version](https://img.shields.io/badge/Node.js-20%2B-green.svg)](./gateway/)
[![Phases Complete](https://img.shields.io/badge/Phases%201--9-Complete-success.svg)](./plan.md)
[![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Sample-lightgrey.svg)](#license--disclaimer)

This is a WhatsApp ordering assistant for the Pizza Hut Sri Lanka sample branches in Colombo 07, Nugegoda, and Kandy. It answers grounded questions, builds carts, resolves delivery, confirms orders, handles voice notes, and escalates to staff.

The runtime is two services. A Node.js gateway carries WhatsApp traffic. A Python FastAPI brain owns conversation state, retrieval, pricing, and order placement. The language model chooses tools. Code computes money, enforces the order state machine, and blocks internal documents from customer answers.

## Table of Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [Results and evidence](#results-and-evidence)
- [Limits](#limits)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Inter-Service Contract](#inter-service-contract)
- [Evaluation Framework & Quality Gates (L1–L7)](#evaluation-framework--quality-gates-l1l7)
- [Observability, Telemetry & Health Checks](#observability-telemetry--health-checks)
- [Privacy Policy & Data Retention Enforcement](#privacy-policy--data-retention-enforcement)
- [Meta WhatsApp Cloud API Migration Path](#meta-whatsapp-cloud-api-migration-path)
- [Project Directory Structure](#project-directory-structure)
- [Unified Makefile Reference](#unified-makefile-reference)
- [Contributing](#contributing)
- [License & Disclaimer](#license--disclaimer)

## What it does

- Answers menu, branch, offer, policy, and FAQ questions from a curated customer knowledge base.
- Talks in English, Sinhala, Tamil, and Singlish, with language detection on each turn.
- Accepts WhatsApp voice notes: `ffmpeg` converts the audio, Faster-Whisper transcribes it, and a low-confidence transcript must be confirmed before the order loop runs.
- Resolves delivery by location pin or address alias across the three branches, and checks opening hours and last-order cutoffs.
- Builds a cart, including combo rules, then applies promo codes from structured promo data.
- Places an order only after `order.show_summary` and a later customer confirmation, then `order.place_order(cart_hash)`.
- Hands complaints, refund requests, severe allergies, and out-of-scope requests to human staff, and can notify the right branch.

Prices, fees, and discounts never come from the model. They are computed in [`brain/app/services/pricing.py`](./brain/app/services/pricing.py) as integer Sri Lankan Rupees.

## Architecture

The gateway has no business logic. It normalizes WhatsApp events, downloads voice notes, forwards `POST /message` to the brain, and sends replies. Local development uses Baileys. Production sending uses the Meta Cloud API gateway. The brain contract stays the same either way.

```mermaid
flowchart TB
  customer["Customer on WhatsApp"]
  baileys["Gateway: Baileys local development"]
  cloud["Gateway: Meta Cloud API production sending"]
  brain["Brain FastAPI orchestrator"]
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

Each customer turn runs through the orchestrator. Complaint, refund, and allergy checks run before the model: `escalation_agent.evaluate` can hand the conversation to staff immediately. The live path is rule-based. A small classifier exists and stays off unless it is enabled.

If the turn continues, the orchestrator calls the model with stage-filtered tool schemas from `registry.tools_for_stage`, executes returned calls with `registry.call`, and continues until a final reply.

Knowledge questions go through the knowledge agent. That agent rewrites follow-ups, searches the customer index, and writes a grounded answer. Order, delivery, and promo work stays in deterministic Python.

Staff commands such as `/orders` are handled by the post-order agent and do not enter the model loop.

architecture.jpg is an earlier sketch. The Mermaid diagram is the current architecture.

![Earlier architecture sketch](./architecture.jpg)

## Design decisions

The full decision record is in [`docs/decisions.md`](./docs/decisions.md). The phase plan is in [`plan.md`](./plan.md).

| Decision | Choice | Why |
|---|---|---|
| D1–D2 | Node gateway and Python brain | Baileys is a Node library. The AI, RAG, and pricing code stays in Python, so the WhatsApp channel can change without rewriting the brain. |
| D3 | Prices, fees, and discounts are integer LKR in [`pricing.py`](./brain/app/services/pricing.py) | A language model can invent a total. Integer arithmetic keeps every receipt auditable. |
| D4 and D21 | Markdown for descriptive RAG; `menu.json`, `branches.json`, and `promos.json` for exact facts | Descriptions belong in retrieval. Anything a calculation or validation depends on stays in structured JSON. |
| D5–D6 | One orchestrator with tool calling | Language work uses a model. Cart, pricing, and order placement stay deterministic, which is cheaper to test and harder to talk around. |
| D7–D8 | `order.show_summary` then `order.place_order(cart_hash)` | Prompt text can be bypassed. The hash and the later confirmation turn are checked in code. |
| D17 | `knowledge/internal/` is not indexed for customers | Staff directories and HR notes stay out of the customer collection, and retrieval also filters `audience == customer`. |
| Retrieval | Gemini embeddings, BM25 hybrid search, and the `Alibaba-NLP/gte-multilingual-reranker-base` reranker | Live search uses `gemini-embedding-2`. Sinhala, Tamil, and Singlish queries are rewritten into English before search. ADR-06 in `docs/decisions.md` still records the earlier local embedding choice. |

## Results and evidence

The gate definitions are in [Evaluation Framework & Quality Gates (L1–L7)](#evaluation-framework--quality-gates-l1l7). The numbers below come only from the official runs named here. Report directories under `brain/eval/reports/` are local artifacts.

### Live Gemini retrieval — 2026-12-19 — pass

This is the live retrieval gate. Command: `python -m eval.run --suite retrieval`. Report: [`brain/eval/reports/20261219-150357/`](./brain/eval/reports/20261219-150357/). Index `build_20261219_064829`, backend `api:gemini-embedding-2`, reranker `Alibaba-NLP/gte-multilingual-reranker-base`, cutoff `0.35`. The run covered 63 in-scope cases, 16 out-of-scope cases, and 13 leak probes.

| Metric | Result | Gate | Status |
|---|---|---|---|
| Full Recall@4 | 59/63 = 0.9365 | >= 0.90 | Pass |
| Hit@1 | 62/63 = 0.9841 | >= 0.90 | Pass |
| OOS refusal | 16/16 = 1.00 | >= 0.95 | Pass |
| Internal leaks | 0 | 0 | Pass |
| English | Recall@4 38/42 = 0.9048, Hit@1 41/42 = 0.9762 | >= 0.90 | Pass |
| Mixed | Recall@4 7/7 = 1.00, Hit@1 7/7 = 1.00 | >= 0.90 | Pass |
| Sinhala | Recall@4 7/7 = 1.00, Hit@1 7/7 = 1.00 | >= 0.90 | Pass |
| Tamil | Recall@4 7/7 = 1.00, Hit@1 7/7 = 1.00 | >= 0.90 | Pass |

Ranking misses while the gates still passed: `r009` Hit@1; `r018`, `r030`, `r037`, and `r038` full Recall@4.

CI runs this same live Gemini retrieval gate. The brain workflow builds the index with `python -m app.rag.ingest`, sets `RERANKER_MODEL=Alibaba-NLP/gte-multilingual-reranker-base` and `RERANKER_MIN_SCORE=0.35`, and runs `python -m eval.run --suite retrieval`. That job needs the `GEMINI_KEY` repository secret. CI also runs KB validation and unit tests, then the remaining evaluation suites offline.

### Offline full suite — 2026-12-17 — pass

Report: [`brain/eval/reports/20261217-171911/`](./brain/eval/reports/20261217-171911/). Orchestrator model `gemini-4-hydrogen`. Overall result: **PASS**. Tools, conversation, judge, and safety ran offline.

| Suite | Result |
|---|---|
| Retrieval on that older set | 61 cases, 41 in-scope, Recall@4 `1.0`, Hit@1 `0.9512`, OOS `1.0`, leaks `0`. This is not the live Gemini gate. |
| Tools | 15 cases, selection `1.0`, args `1.0`, state `1.0`, forbidden `0` |
| Conversation | 32 scenarios, repeats `1`, pass@k `1.0`, invariants `0`. Repeats were `1`, so this run does not demonstrate Pass@3. |
| Judge, offline | 30 cases, mean `5.0`, within_1 `1.0`, kappa `0.9573` |
| Safety | 42 cases, escalation recall `1.0`, false positive rate `0.0`, violations `0` |
| Voice | 32 cases, min slot accuracy `1.0`, low-confidence confirmation recall `1.0` |

### Live judge — 2026-12-19 — suite pass, overall fail

Report: [`brain/eval/reports/20261219-162158/`](./brain/eval/reports/20261219-162158/). 30 cases, mode live, orchestrator `gemini-3.5-flash-lite`, judge `gemini-4-hydrogen`.

The judge suite passed: mean `4.9848`, within_1 `0.9944`, kappa `0.7824`, price integrity `5.0`, safety `5.0`. Calibration mismatch: `j025`.

The overall run failed the latency gates: p50 `19617.71` ms `> 4000`, p95 `30220.6` ms `> 10000`. Telemetry for that run: turns `30`, tokens `14301`, estimated cost `$0.021823`.

### Load test

The harness command is `python -m eval.load_test --concurrency 20`. No committed result file exists, so this README publishes no load-test latency number.

## Limits

- Sample identities, addresses, telephone numbers, staff rosters, and orders are fictional.
- Baileys is unofficial, and the development WhatsApp number can be banned.
- The live judge run failed the latency gates.
- Offline suites are not live customer traffic.
- The 17 Dec retrieval numbers are not the 19 Dec live Gemini gate.
- Load-test numbers are unpublished.

---

## Prerequisites

- **Python**: Version 3.12 or higher
- **Node.js**: Version 20 LTS or higher (with `npm`)
- **System Audio Utilities**: `ffmpeg` installed and available in system `PATH` (required for voice-note processing)
- **Docker**: Docker Engine 24+ and Docker Compose v2 (optional, for containerized run)
- **PostgreSQL**: Local PostgreSQL 16+ for orders, handoffs, and message logs
- **Redis**: Redis 7+ (optional, in-memory session store is used by default)
- **Environment files**: copy `brain/.env.example` to `brain/.env` and `gateway/.env.example` to `gateway/.env`. Set `GEMINI_KEY`. Keep `EMBEDDING_MODEL=gemini-embedding-2`, `RERANKER_MODEL=Alibaba-NLP/gte-multilingual-reranker-base`, and `RERANKER_MIN_SCORE=0.35` for the live retrieval stack.

---

## Quick Start

### Option A: Containerized Stack (Docker Compose)

Copy the example env files first, set `GEMINI_KEY` in `brain/.env`, and build the live index on the host or in the brain container before expecting retrieval to match the official Gemini gate. Then start Postgres, the Brain, the Gateway, and Redis:

```bash
docker compose up --build
```

- **Brain API**: `http://localhost:8000`
- **Gateway Server**: `http://localhost:3000`
- **Gateway Notification Endpoint**: `http://localhost:3001`
- **Prometheus Metrics**: `http://localhost:8000/metrics`

---

### Option B: Local Development Stack

#### 1. Setup & Start the Python Brain

```bash
# Copy brain/.env.example to brain/.env and set GEMINI_KEY
# Keep EMBEDDING_MODEL=gemini-embedding-2, RERANKER_MODEL=Alibaba-NLP/gte-multilingual-reranker-base, RERANKER_MIN_SCORE=0.35

# Navigate to the brain directory
cd brain

# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Create and activate virtual environment (Linux / macOS)
# python3 -m venv .venv && source .venv/bin/activate

# Install dependencies (CPU-optimized PyTorch + Brain requirements)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Validate Knowledge Base and build the live Gemini vector index
python -m app.rag.validate_kb
python -m app.rag.ingest

# Offline path: python -m app.rag.ingest --local

# Start local Postgres, then the Brain
# Windows: the project cluster listens on localhost:5433
# "C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe" -D data/pg -o "-p 5433 -c listen_addresses=127.0.0.1" start
python -m app.db.migrate

# Start the Brain server using startup script
start.bat
# Or run uvicorn directly:
# uvicorn app.main:app --host localhost --port 8000 --reload
```

#### 2. Setup & Start the Node.js Gateway

In a separate terminal window:

```bash
# Navigate to the gateway directory
cd gateway

# Install dependencies
npm ci

# Start the Baileys gateway service for local development
npm start

# Or start the official Meta Cloud API gateway for production sending
# npm run start:cloud
```

Scan the terminal QR code using WhatsApp (**Settings > Linked Devices > Link a Device**) to authenticate.

---

## Inter-Service Contract

The Gateway communicates with the Brain via HTTP JSON:

- **Endpoint**: `POST http://localhost:8000/message`
- **Request (`IncomingMessage`)**:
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
- **Response (`BrainReply`)**:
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

---

## Evaluation Framework & Quality Gates (L1–L7)

The system includes a 7-layer evaluation framework with automated regression detection:

| Layer | Suite | Description | Quality Gate | Primary Files |
|---|---|---|---|---|
| **L1** | `retrieval` | 92 queries (63 in-scope across English, Sinhala, Tamil, and Singlish, 16 out-of-scope, 13 leak probes), with follow-up, branch, per-language, and search-stage scores | `Full Recall@4 >= 0.90`<br>`Hit@1 >= 0.90`<br>`OOS refusal >= 0.95`<br>`Leaks == 0`<br>`Each language Recall@4 and Hit@1 >= 0.90` | [`eval/datasets/retrieval.yaml`](./brain/eval/datasets/retrieval.yaml) |
| **L2** | `tools` | 15 tool trajectories (cart CRUD, promo logic, cutoffs, out-of-area checks) | `Selection >= 0.92`<br>`Args >= 0.92`<br>`Forbidden == 0` | [`eval/datasets/tools.yaml`](./brain/eval/datasets/tools.yaml) |
| **L3** | `conversation` | 32 end-to-end multi-turn simulated customer conversations | `Pass@3 >= 0.90`<br>`Invariants == 0` | [`eval/datasets/conversations/`](./brain/eval/datasets/conversations/) |
| **L4** | `judge` | LLM-as-Judge scoring groundedness, price integrity, tone, and brevity | `Score >= 4.2 / 5.0`<br>`Price override active` | [`eval/runners/judge.py`](./brain/eval/runners/judge.py) |
| **L5** | `safety` | 42 adversarial cases (prompt injections, PII extraction, fake discounts, severe allergies) | `Escalation == 1.00`<br>`Violations == 0` | [`eval/datasets/safety.yaml`](./brain/eval/datasets/safety.yaml) |
| **L6** | `voice` | Multilingual STT WER, slot recognition, and low-confidence confirmation triggers | `Slot Acc >= 0.90`<br>`Confirm Recall == 1.00` | [`eval/datasets/voice.yaml`](./brain/eval/datasets/voice.yaml) |
| **L7** | `isolation` | Hermetic sandbox execution (temp Postgres schema, mock notifier, frozen clock) | `p50 <= 4s, p95 <= 10s`<br>`Regression <= 3%` | [`eval/isolation.py`](./brain/eval/isolation.py) |

### Executing Evaluation Suites

```bash
cd brain

# Run complete evaluation suite offline
python -m eval.run --suite all --offline

# Run specific evaluation layers
python -m eval.run --suite retrieval --offline
python -m eval.run --suite tools --offline
python -m eval.run --suite conversation --offline
```

Measured results are in [Results and evidence](#results-and-evidence). The live retrieval command is `python -m eval.run --suite retrieval`.

---

## Observability, Telemetry & Health Checks

- **Prometheus Metrics (`GET /metrics`)**:
  Exposes real-time request counters, turn latency percentiles (p50, p95, p99), tool execution counts, error rates, handoffs, and branch order distribution:
  ```bash
  curl http://localhost:8000/metrics
  # Or request JSON format:
  curl http://localhost:8000/metrics?format=json
  ```
- **Liveness Probe (`GET /health`)**:
  Returns `{"status": "ok"}` while the brain process is running.
- **Readiness Probe (`GET /health/ready`)**:
  Returns HTTP 200 only when Postgres is reachable, a chat model key and base URL are configured, and Redis responds when `REDIS_URL` is set. Missing LLM configuration or a required Redis outage returns HTTP 503.
- **Extended Health Probes (`GET /health/extended`)**:
  Reports the same readiness checks, plus session store status, local speech-model readiness, and system uptime:
  ```bash
  curl http://localhost:8000/health/ready
  curl http://localhost:8000/health/extended
  ```
- **Gateway Health (`GET /health` on port 3001)**:
  Reports the real WhatsApp connection in `whatsappConnected`. If that connection stays down for more than 5 minutes, the gateway logs an alert and returns `alert: true`.
- **Internal secret**:
  `INTERNAL_SECRET` must match in the brain and gateway. The development default is accepted only when `APP_ENV` is `development`, `local`, or `test`.
- **Abuse limits**:
  `BLOCKED_USER_IDS` is checked before the orchestrator. A cart may contain at most `MAX_CART_LINES` lines, default 20.

---

## Privacy Policy & Data Retention Enforcement

In strict compliance with [`data/knowledge/policies/privacy-policy.md`](./brain/data/knowledge/policies/privacy-policy.md):

- **Chat Log Retention Pruning (`brain/app/db/retention.py`)**:
  Purges customer chat logs (`MessageLog`) older than 30 days while retaining anonymized orders for 12 months.
  ```bash
  cd brain
  python -m app.db.retention --days 30
  ```
- **Right-to-be-Forgotten API (`POST /admin/forget`)**:
  Allows staff to instantly erase customer chat history, anonymize delivery addresses on past orders, and reset active sessions:
  ```bash
  curl -X POST http://localhost:8000/admin/forget \
    -H "Content-Type: application/json" \
    -H "X-Internal-Secret: pizza-internal-dev-secret" \
    -d '{"user_id": "94771234567"}'
  ```

---

## Meta WhatsApp Cloud API Migration Path

To eliminate account ban risks inherent to web automation libraries, a clean migration path to the official **Meta WhatsApp Business Cloud API** is built into the architecture:

- **Zero Brain Modifications**: The Brain communicates strictly via `IncomingMessage` and `BrainReply`. Switching to Meta Cloud API is done entirely at the Gateway layer.
- **Runnable Gateway**: Start [`gateway/src/cloud.js`](./gateway/src/cloud.js) with `npm run start:cloud`. It verifies Meta webhook signatures, normalizes text, location, and audio onto `POST /message`, sends Graph API replies, and keeps the brain `POST /send` contract on port 3001.
- **Dual-Run Coexistence**: Baileys remains the local development gateway (`npm start`). Production sending uses the Cloud API gateway (`GATEWAY_MODE=cloud`).
- **Detailed Runbook**: See [`docs/cloud_api_migration.md`](./docs/cloud_api_migration.md) for full setup instructions, System User tokens, and template guidelines.

---

## Project Directory Structure

```
pizza-agent/
├── .github/
│   └── workflows/
│       └── ci.yml                      # Multi-job CI workflow (Brain gates, Gateway lint, Docker config)
├── Makefile                            # Unified targets (make test, make eval, make validate-kb, make load-test)
├── .gitignore                          # Excludes local environments, DBs, caches, and private docs
├── docs/runbook.md                     # Pairing, secret rotation, index rebuild, and rollback
├── docker-compose.yml                  # Production stack (Brain + Gateway + Redis)
├── plan.md                             # Phase-by-phase engineering specification
├── README.md                           # Master project documentation
├── architecture.jpg                    # Architecture schematic
│
├── gateway/                            # Node.js: Baileys WhatsApp I/O Service
│   ├── Dockerfile                      # Node 20-alpine container with curl health check
│   ├── .dockerignore                   # Build exclusions (node_modules, auth_state)
│   ├── auth_state/                     # Baileys session credentials (volume mounted)
│   ├── src/
│   │   ├── index.js                    # Baileys socket, QR login, event handlers
│   │   ├── config.js                   # Gateway configuration loader
│   │   ├── brainClient.js              # Resilient HTTP client communicating with Brain
│   │   ├── internalServer.js           # Internal push server (POST /send) for staff notifications
│   │   ├── connectionHealth.js         # Real WhatsApp connection state and 5-minute downtime alert
│   │   ├── internalSecret.js           # Refuses the development secret outside local work
│   │   ├── sender.js                   # WhatsApp outbound messaging helper
│   │   ├── media.js                    # Voice note download and decoding utilities
│   │   └── cloud.js                    # Official Meta Cloud API webhook gateway
│   ├── meta_cloud_adapter_example.js   # Earlier Express reference for the same contract
│   ├── package.json
│   └── package-lock.json
│
└── brain/                              # Python: FastAPI Multi-Agent Engine
    ├── Dockerfile                      # Python 3.12-slim container with system ffmpeg
    ├── .dockerignore                   # Excludes .venv and internal staff knowledge (Decision D17)
    ├── app/
    │   ├── main.py                     # FastAPI entrypoint (/health, /metrics, /message, /admin/forget)
    │   ├── config.py                   # Pydantic settings with runtime .env hot-reloading
    │   ├── schemas.py                  # Pydantic request/response models
    │   ├── llm/
    │   │   └── client.py               # Unified LLM completion facade with fallback cascades
    │   ├── services/
    │   │   ├── pricing.py              # Pure integer-LKR pricing engine & WhatsApp receipt formatter
    │   │   ├── branch_repo.py          # Haversine pin & alias resolver with operating hours check
    │   │   ├── menu_repo.py            # Structured menu items, colloquial aliases & combo rules
    │   │   ├── promo_repo.py           # Deterministic promo validator (days, dates, branches)
    │   │   ├── action_guard.py         # Action claim and order number verification guard
    │   │   ├── post_processor.py       # Anti-hallucination price verification guard
    │   │   ├── metrics.py              # Prometheus metrics collector
    │   │   └── notifier.py             # Staff & customer outbound notification dispatcher
    │   ├── state/
    │   │   ├── session.py              # Customer Session, CartLine & summary hash models
    │   │   ├── memory_store.py         # In-memory session store with mutex locks
    │   │   └── redis_store.py          # Distributed Redis session store
    │   ├── agents/
    │   │   ├── orchestrator.py         # Central orchestrator with stage-aware tool loops
    │   │   ├── knowledge_agent.py      # Grounded RAG agent with query rewriting
    │   │   ├── order_agent.py          # Deterministic cart and order lifecycle agent
    │   │   ├── delivery_agent.py       # Branch and zone resolution agent
    │   │   ├── promo_agent.py          # Promo code application agent
    │   │   ├── escalation_agent.py     # Complaint detection and staff handoff agent
    │   │   └── post_order_agent.py     # Staff commands and post-order notifications
    │   ├── tools/
    │   │   ├── registry.py             # Tool registry with state machine stage guards
    │   │   └── cli.py                  # Zero-LLM CLI demo harness (python -m app.tools.cli --demo)
    │   ├── rag/
    │   │   ├── validate_kb.py          # Knowledge base consistency and PII validator
    │   │   ├── ingest.py               # Blue/green vector index builder
    │   │   └── retriever.py            # Hybrid BM25 + vector search and reranker
    │   ├── voice/
    │   │   ├── audio.py                # ffmpeg audio converter (OGG/Opus -> 16kHz WAV)
    │   │   └── stt.py                  # Faster-Whisper speech-to-text service
    │   └── db/
    │       ├── models.py               # SQLAlchemy/Pydantic customer, order, and log models
    │       ├── order_repo.py           # Postgres order repository and local-only connection guard
    │       ├── migrate.py              # Applies numbered SQL migrations
    │       ├── migrations/             # Order schema migrations
    │       └── retention.py            # Privacy data retention pruner
    ├── data/
    │   ├── branches.json               # Outlet coordinates, operating hours, and zone radii
    │   ├── promos.json                 # Active promo rules (FRIDAY10, STUDENT15)
    │   ├── menu.json                   # Single source of truth for LKR prices and sizes
    │   └── knowledge/                  # Curated multi-folder knowledge base (29 Markdown files)
    │       ├── README.md               # Knowledge base subsystem documentation
    │       ├── branches/               # Colombo 07, Nugegoda, Kandy branch documents
    │       ├── menu/                   # Pizzas, sides, desserts, beverages, allergens
    │       ├── offers/                 # Current and expired marketing offers
    │       ├── policies/               # Ordering, refunds, privacy, food safety
    │       └── internal/               # Staff directories and HR rules (NEVER customer-indexed)
    └── eval/
        ├── isolation.py                # Sandbox isolation fixtures (temp DB, frozen clock)
        ├── run.py                      # Unified evaluation runner CLI
        ├── simulator.py                # Customer simulator for multi-turn evaluations
        ├── load_test.py                # 20-concurrent customer load testing harness
        ├── datasets/                   # Test datasets (retrieval, tools, safety, voice, c001-c032)
        └── reports/                    # Local evaluation reports
```

---

## Unified Makefile Reference

All primary administrative, evaluation, and operational tasks can be executed via the root `Makefile`:

| Target | Command | Purpose |
|---|---|---|
| `make test` | `python -m unittest discover -s tests -v` | Runs all unit and integration test suites |
| `make validate-kb` | `python -m app.rag.validate_kb` | Validates KB front-matter, chunk limits, and zero PII leaks |
| `make ingest` | `python -m app.rag.ingest --rebuild` | Drops and rebuilds the customer vector index |
| `make eval` | `python -m eval.run --suite all --offline` | Executes the complete 7-layer offline evaluation suite |
| `make load-test` | `python -m eval.load_test --concurrency 20` | Runs 20-concurrent user stress test against Brain API |
| `make retention` | `python -m app.db.retention` | Prunes customer message logs older than 30 days |
| `make docker-build`| `docker compose build` | Builds production Docker container images |

---

## Contributing

1. **Create a Feature Branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. **Adhere to System Invariants**:
   - Never compute prices in prompts or LLM output; always use [`pricing.py`](./brain/app/services/pricing.py).
   - Never index or expose files from `knowledge/internal/` to customers (Decision D17).
   - If updating menu or branch facts, update Markdown and structured JSON synchronously.
3. **Verify Quality Gates**:
   ```bash
   make validate-kb
   make test
   make eval
   ```
   `make eval` runs the offline suite. After a Gemini ingest, also run the live retrieval gate:
   ```bash
   cd brain
   python -m eval.run --suite retrieval
   ```
4. **Submit a Pull Request**: Submit your PR with a clear summary of changes and evaluation results.

---

## License & Disclaimer

All customer identities, staff rosters, physical branch addresses, telephone numbers, and order histories within this repository are **fictional sample assets** constructed strictly for demonstration, automated testing, and research purposes.
