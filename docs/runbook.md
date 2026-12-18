# Operations Runbook: Pizza Hut WhatsApp Agent

This runbook documents operational procedures for maintaining, configuring, and recovering the WhatsApp ordering system in production.

---

## 1. Authentication & WhatsApp Session Management

### Initial Pairing
1. Start the gateway service:
   ```bash
   cd gateway
   npm start
   ```
2. Scan the terminal QR code using WhatsApp on the designated business/operator phone (**Settings > Linked Devices > Link a Device**).
3. Session credentials are encrypted and stored in `gateway/auth_state/`.

### Re-pairing After Logout or Desync
If Baileys disconnects or credentials become invalid:
1. Stop the gateway process.
2. Delete corrupted session tokens:
   ```bash
   # Linux/macOS
   rm -rf gateway/auth_state/*
   # Windows PowerShell
   Remove-Item -Recurse -Force gateway\auth_state\*
   ```
3. Restart the gateway (`npm start`) and scan the newly generated QR code.

### Incident Playbook: Banned Phone Number
If WhatsApp flags or restricts the development number:
1. Stop the gateway immediately to prevent automated retries.
2. Prepare a backup SIM / number.
3. Purge `gateway/auth_state/*`.
4. Update `STAFF_NOTIFY_JIDS` in `brain/.env` if staff contact numbers changed.
5. Re-link using the backup number, or cut over to the official Meta Cloud API gateway (`npm run start:cloud`, see `docs/cloud_api_migration.md`).

---

## 2. API Key & Secret Rotation

The system dynamically hot-reloads `.env` configuration changes without restarting the brain process:

1. **Rotating LLM API Keys (`CODECRAFT_KEY` or `OPENAI_API_KEY`)**:
   - Open `brain/.env`.
   - Update `CODECRAFT_KEY=cc_new_secret_key...`
   - Save the file.
   - The Brain detects the updated file timestamp on the next turn and instantiates new client pools.
2. **Rotating Internal Secret (`INTERNAL_SECRET`)**:
   - Set the same unique `INTERNAL_SECRET` in both `brain/.env` and `gateway/.env`.
   - Local development may keep `pizza-internal-dev-secret` while `APP_ENV` is `development`, `local`, or `test`.
   - Outside local development, both services refuse to start when the secret is missing or still the development default.
   - Restart the gateway process so the outbound `/send` header matches the brain's expectation.
3. **Blocking an abusive chat**:
   - Add the WhatsApp user id to `BLOCKED_USER_IDS` in `brain/.env` as a comma-separated list.
   - The brain rejects that user before speech-to-text and before the orchestrator.

---

## 3. Knowledge Base Operations & Updates

Whenever menu prices, branch hours, or marketing offers change, follow this strict update workflow:

```
Edit Markdown/JSON ──▶ Run validate_kb ──▶ Ingest Index ──▶ Run Retrieval Eval ──▶ Deploy
```

1. **Edit Markdown Chunks & Structured JSON**:
   - For menu items: update `brain/data/knowledge/menu/*.md` AND `brain/data/menu.json` together (D19).
   - For promos: update `brain/data/knowledge/offers/current-offers.md` AND `brain/data/promos.json`.
   - For branch hours/zones: update `brain/data/knowledge/branches/*.md` AND `brain/data/branches.json`.
   - Update the `last_updated: YYYY-MM-DD` front matter in modified `.md` files.

2. **Validate Consistency**:
   ```bash
   cd brain
   python -m app.rag.validate_kb
   ```
   *Must exit with 0 errors. If markdown and JSON disagree, fix before proceeding.*

3. **Re-Index Vector Embeddings**:
   ```bash
   cd brain
   python -m app.rag.ingest --local
   ```
   *Verify output reports: `internal chunks indexed: 0`.*

4. **Verify Retrieval Quality**:
   ```bash
   cd brain
   python -m eval.run --suite retrieval
   ```
   *Must satisfy `Recall@4 >= 0.90` and `Internal Leaks == 0`.*

---

## 4. Disaster Recovery & Fallback Procedures

### Primary LLM Provider Outage
If the primary model (`gpt-5.5` or `claude-sonnet-5-5`) encounters high latency, 402 payment errors, or 500 outages:
1. The orchestrator automatically cascades to the secondary fallback model (`gemini-3.7-flash` or `claude-haiku-5-5`).
2. If all LLM providers fail simultaneously:
   - The Fast-Greeting interceptor continues handling "hi/hello" without LLMs.
   - Ordering requests return graceful fallbacks apologizing for temporary connection delays and offering staff handoff.

### Prompt Rollback
System prompts are strictly versioned in `brain/app/agents/prompts/`:
1. If a prompt release introduces regressions, change `PROMPT_VERSION` in `brain/app/agents/orchestrator.py`:
   ```python
   PROMPT_VERSION = "orchestrator_v1" # revert to previous stable version
   ```

---

## 5. Local Postgres

Orders, handoffs, and message logs live in local Postgres. `DATABASE_URL` must use a local host (`127.0.0.1`, `localhost`, or the Compose service name `postgres`).

```bash
cd brain
python -m app.db.migrate
pg_dump "$DATABASE_URL" > orders_backup.sql
```

On first start, an empty Postgres database imports `data/orders.db` if that SQLite file is present.

## 6. Monitoring & Health Probes

- **Liveness Probe**: `GET http://127.0.0.1:8000/health` (returns `{"status": "ok"}`)
- **Readiness Probe**: `GET http://127.0.0.1:8000/health/ready` (HTTP 503 unless Postgres, LLM configuration, and Redis when `REDIS_URL` is set are ready)
- **Extended Probe**: `GET http://127.0.0.1:8000/health/extended` (same checks, plus STT and uptime)
- **Telemetry Metrics**: `GET http://127.0.0.1:8000/metrics` (Prometheus exposition format)
- **Gateway Health**: `GET http://127.0.0.1:3001/health` reports the real WhatsApp connection state in `whatsappConnected`. A socket object alone is not treated as connected. If the connection stays down for more than 5 minutes, the gateway logs an alert and sets `alert` to `true`.

## 7. Clean-machine verification

From a fresh checkout:

1. Copy `brain/.env.example` to `brain/.env` and `gateway/.env.example` to `gateway/.env`, then set a chat model key.
2. Start local Postgres and apply migrations: `python -m app.db.migrate`.
3. Validate and, if needed, rebuild the knowledge index: `python -m app.rag.validate_kb` and `python -m app.rag.ingest --local`.
4. Start the brain and confirm `GET /health` is live and `GET /health/ready` reports database and LLM status.
5. Start the gateway. Before the QR scan, `GET http://127.0.0.1:3001/health` must report `whatsappConnected: false`. After pairing, it must report `true`.
6. Run `python -m eval.run --suite all --offline` and `docker compose build`.
