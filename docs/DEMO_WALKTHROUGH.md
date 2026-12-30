# Local Demo Walkthrough

This walkthrough demonstrates Suburb Scout end-to-end on a local machine using Docker Compose (`pgvector/pgvector:pg16` + `redis:7-alpine`) and the illustrative 40-suburb Greater Melbourne seed dataset (`data/seed/`). No personal data or cloud credentials are required for Steps 1–7.

## 1. Start Backing Services & Bootstrap Data

```bash
uv sync --dev
uv run poe up
uv run poe migrate
uv run poe ingest
uv run poe index-guides
```

Expected output:
- `uv run poe ingest` upserts 40 Melbourne suburbs with rental and crime metrics.
- `uv run poe index-guides` indexes 40 qualitative suburb guides under `embedding_model='local-hash-v1'`.

## 2. Create API Keys (Normal + Low-Capacity Rate-Limit Demo)

API keys are generated once and stored as SHA-256 hashes only:

```bash
# Standard demo key (default capacity=20, refill=0.5/sec)
uv run poe create-api-key --name demo-client

# Low-capacity key specifically for demonstrating HTTP 429 rate limiting
uv run poe create-api-key --name demo-429 --capacity 2 --refill-per-sec 0.1
```

Save the printed raw keys in shell variables (for example `DEMO_KEY` and `LIMITED_KEY`).

## 3. Start the API Server

```bash
uv run poe dev
```

The FastAPI server listens on `http://127.0.0.1:8000`.

## 4. Verify Liveness & Readiness Probes

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/ready
```

- `/health` returns `200 OK` with `{"status":"ok","service":"suburb-scout",...}` (no DB/Redis dependency).
- `/ready` probes PostgreSQL (`SELECT 1`) and Redis (`PING`), returning `200 OK` with `{"status":"ready","checks":{"postgres":"ok","redis":"ok"}}`.

## 5. Query Authenticated Suburb Endpoints

```bash
# List suburbs within 25 minutes of CBD
curl -i -H "X-API-Key: $DEMO_KEY" \
  "http://127.0.0.1:8000/v1/suburbs?max_commute_mins=25&limit=5"

# Fetch a single suburb profile (includes rental and crime metrics)
curl -s -H "X-API-Key: $DEMO_KEY" \
  http://127.0.0.1:8000/v1/suburbs/carlton-north
```

Notice the response headers include `X-Request-ID`, `X-RateLimit-Limit`, and `X-RateLimit-Remaining`.

## 6. Trigger RFC 9457 Error Responses (`401` and `429`)

```bash
# Missing API key -> 401 application/problem+json
curl -i http://127.0.0.1:8000/v1/suburbs

# Exhaust the 2-token bucket -> 3rd rapid call returns 429 + Retry-After
curl -s -o /dev/null -w "%{http_code}\n" -H "X-API-Key: $LIMITED_KEY" "http://127.0.0.1:8000/v1/suburbs?limit=1"
curl -s -o /dev/null -w "%{http_code}\n" -H "X-API-Key: $LIMITED_KEY" "http://127.0.0.1:8000/v1/suburbs?limit=1"
curl -i -H "X-API-Key: $LIMITED_KEY" "http://127.0.0.1:8000/v1/suburbs?limit=1"
```

## 7. Exercise the Full Agent Loop Offline (Zero AWS Credentials)

Run the 45-query benchmark with Cold vs Warm cache ablation against your local PostgreSQL database:

```bash
uv run poe eval
```

This runs the real `AgentOrchestrator`, all 6 grounded tools (`search_suburbs`, `get_suburb_profile`, `compare_suburbs`, `score_suburb`, `commute_time`, `search_suburb_guides`), dynamic SQL ground-truth checks, and Cold/Warm cache ablation at `$0` cloud cost.

## 8. Optional: Live Amazon Bedrock Chat (`POST /v1/chat`)

`POST /v1/chat` invokes Amazon Bedrock (`BEDROCK_MODEL_ID`, default `amazon.nova-micro-v1:0` in `ap-southeast-2`).

- **Without AWS credentials / Bedrock model access**: returns `503 Service Unavailable` in RFC 9457 `application/problem+json` format (and emits `ChatErrorCount=1` EMF telemetry).
- **With valid AWS credentials** (e.g. run `aws sso login --profile <sso-profile>` and set `AWS_PROFILE` to that profile, or export access-key environment variables, in the terminal that runs `uv run poe dev`). Profiles created by `aws login` are not supported by the locked dependencies, which do not include `botocore[crt]`.

```bash
curl -s -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $DEMO_KEY" \
  -d '{"message": "Recommend 3 safe suburbs under $550/wk within 30 mins of CBD", "profile": "student", "property_type": "1br_flat"}'
```

The response includes `answer`, grounded `recommendations` cards, per-step `trace` (with tool calls and `estimated_cost_usd`), and aggregate `usage`.

## 9. Clean Up

```bash
uv run poe down
```
