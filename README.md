# Suburb Scout

[![CI](https://github.com/vivalavidax123/suburb-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/vivalavidax123/suburb-scout/actions/workflows/ci.yml)

Melbourne suburb recommendation agent backend built with FastAPI, PostgreSQL (`pgvector`), Redis, Amazon Bedrock, and Terraform.

Users describe housing preferences in natural language (budget, commute time to CBD, safety, lifestyle), and the agent orchestrates deterministic SQL tools, public transport lookups, and hybrid RAG retrieval to recommend suburbs with grounded explanations.

## Architecture

The codebase follows a strict inward-pointing layered architecture:

```text
app/api/           -> HTTP routes, request/response schemas, dependency wiring
app/services/      -> Business logic, agent loop, caching, orchestration
app/repositories/  -> PostgreSQL, Redis, and external API adapters
app/domain/        -> Pure domain models and port interfaces (framework-free)
```

### Target Cloud Topology (AWS `ap-southeast-2`)

- **Compute**: API Gateway (HTTP API) -> AWS Lambda (FastAPI container image via Lambda Web Adapter)
- **Database**: Amazon RDS PostgreSQL (`pgvector`) for suburb metrics and vector search
- **LLM & Embeddings**: Amazon Bedrock (Converse API + Titan Embeddings V2) behind a Port & Adapter interface
- **Cache & Rate Limiting**: Redis (Upstash in cloud, local container in dev)
- **IaC & CI/CD**: Terraform (S3 remote state) + GitHub Actions with OIDC

## Local Quick Start

### Prerequisites

- Python 3.13 (managed automatically by `uv`)
- [`uv`](https://docs.astral.sh/uv/)
- Docker Desktop (for local PostgreSQL + `pgvector` and Redis)

### Setup & Run

```bash
# 1. Install dependencies (including dev tools)
uv sync --dev

# 2. (Optional) Copy environment template
cp .env.example .env

# 3. Start local PostgreSQL (pgvector) and Redis
uv run poe up

# 4. Run database migrations, idempotent data ingestion, and RAG guide indexing
uv run poe migrate
uv run poe ingest
uv run poe index-guides

# 5. Create a local API key (stored as SHA-256 hash only)
uv run poe create-api-key --name local-dev

# 6. Run the API server locally
uv run poe dev
```

Verify the liveness, readiness, and authenticated suburb endpoints:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl -H "X-API-Key: <your-api-key>" "http://127.0.0.1:8000/v1/suburbs?max_commute_mins=25&limit=5"
curl -H "X-API-Key: <your-api-key>" http://127.0.0.1:8000/v1/suburbs/carlton-north
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your-api-key>" \
  -d '{"message": "Recommend 3 safe suburbs under $550/wk within 30 mins of CBD", "profile": "student", "property_type": "1br_flat"}'
```

`POST /v1/chat` runs a bounded multi-step tool-calling agent over Amazon Bedrock Converse API (`BEDROCK_MODEL_ID`, default `amazon.nova-micro-v1:0` in `ap-southeast-2`) with parameterized SQL tools (`search_suburbs`, `get_suburb_profile`, `compare_suburbs`, `score_suburb`, `commute_time`) plus hybrid RAG (`search_suburb_guides` combining `pgvector` HNSW cosine search and PostgreSQL full-text search via RRF), returning a grounded answer, structured suburb recommendations, per-step tool traces, and token usage. With `property_type: "all"`, rent is the reported all-properties median for the suburb's latest quarter; if none exists, it is derived as the unweighted median of that quarter's per-property-type medians (tool results mark which via `rent_basis`).

### Hybrid RAG & Three-Tier Redis Caching

- **Guide Indexing**: Run `uv run poe index-guides` after `uv run poe ingest` to index qualitative suburb guides (`suburb_documents`). Supports `--provider local` (deterministic offline hashing) and `--provider bedrock` (`amazon.titan-embed-text-v2:0`).
- **3-Tier Redis Caching** (`CACHE_ENABLED=true`):
  - **Embeddings** (`emb:{model_id}:{sha256}`, TTL 7d)
  - **Exact LLM responses** (`llm:{model_id}:{sha256}`, TTL 1h — exact match only, never semantic)
  - **External PTV commute lookups** (`ptv:{slug}:cbd:{15m_bucket}`, TTL 15m — skips `baseline_db` fallbacks)
- **Failure Policy**: Cache decorators fail open on Redis cache errors (logging a warning and falling through to the origin), while the token-bucket rate limiter intentionally fails closed (`503`) on a full Redis outage to protect LLM spend.

### Observability & Cost Tracking (CloudWatch EMF)

- **Per-Call LLM Cost Estimates**: `POST /v1/chat` includes lower-bound USD cost estimates (`usage.estimated_cost_usd` and `trace[*].estimated_cost_usd`) computed from Sydney (`ap-southeast-2`) on-demand Bedrock Converse pricing. Tier-2 Redis cache hits report `$0.0`.
- **CloudWatch Embedded Metric Format (EMF)** (`METRICS_EMF_ENABLED=true`, `METRICS_NAMESPACE=SuburbScout`): emits single-line EMF JSON to stdout using a single low-cardinality dimension set (`ServiceName`, `Environment`, `Operation`) for HTTP requests (`http_request`, excluding `/health` and `/ready` probes), chat agent runs (`chat_agent`, both success and failure), and three-tier cache lookups (`cache_embedding`, `cache_llm`, `cache_commute`), with `request_id` attached as a root metadata property for CloudWatch Logs Insights correlation.
- **Dashboard Template**: [infra/cloudwatch/dashboard.json](infra/cloudwatch/dashboard.json) provides a ready-to-deploy 24-column CloudWatch Dashboard definition matching the emitted EMF metrics and dimensions.

All `/v1/*` endpoints require `X-API-Key`, enforce atomic Redis Lua token-bucket rate limiting (`X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `429` + `Retry-After` when exhausted), propagate `X-Request-ID`, and return errors in RFC 9457 (`application/problem+json`) format.

### Quality Checks

```bash
uv run poe lint              # ruff check + format check
uv run poe typecheck         # mypy strict mode
uv run poe test              # fast unit tests (no Docker required)
uv run poe test-cov          # unit tests with coverage report and gate
uv run poe test-integration  # PostgreSQL + Redis integration tests
uv run poe eval              # 45-query offline evaluation & Cold/Warm cache ablation
uv run poe check             # run lint + typecheck + unit tests
```

### Container Build

```bash
docker build -t suburb-scout:local .
docker run --rm -p 8000:8000 suburb-scout:local
curl http://127.0.0.1:8000/health
```

The production [Dockerfile](Dockerfile) includes AWS Lambda Web Adapter (`/opt/extensions/lambda-adapter`), which stays inert during local `docker run` and translates API Gateway HTTP API v2 proxy events on AWS Lambda with zero application code changes.

### AWS Deployment (Terraform & GitHub Actions OIDC)

Infrastructure as Code lives under `infra/terraform/` (`bootstrap/` for the S3 remote-state bucket with native `use_lockfile = true` locking, `modules/network_db/`, `modules/api_lambda/`, `modules/github_oidc/`, and `envs/prod/`):

- **Cost-Capped Topology**: Lambda runs outside a VPC (avoiding `~$38/month` NAT Gateway / VPC interface endpoint charges) while RDS PostgreSQL 16 (`db.t4g.micro`, `pgvector`-ready) enforces TLS (`rds.force_ssl=1`), uses a 32-character random password stored in SSM Parameter Store (`SecureString`, `connect_timeout=5`), and defaults to a fail-closed security group (`allowed_db_cidrs = []`). An EventBridge Scheduler job stops RDS nightly at `23:00 Australia/Melbourne` (start manually via `aws rds start-db-instance` before demos).
- **Cold-Start Secret Loading**: On AWS Lambda, setting the process environment variable `SSM_PARAMETER_PREFIX=/suburb-scout/prod` loads allowlisted secrets (`DATABASE_URL`, `REDIS_URL`, `PTV_DEV_ID`, `PTV_API_KEY`) from SSM Parameter Store at startup without storing plaintext secrets in Git or Lambda environment variables.
- **First-Apply Bootstrap & OIDC Deploys**: Apply `infra/terraform/bootstrap` once, copy `backend.hcl.example` and `terraform.tfvars.example` in `infra/terraform/envs/prod/`, run `terraform apply -target=module.api_lambda.aws_ecr_repository.app`, push an initial `linux/amd64` image (`--provenance=false`), then run full `terraform apply`. Subsequent container deployments run via `.github/workflows/deploy.yml` using short-lived GitHub Actions OIDC STS tokens (zero long-lived AWS access keys).

Stop local containers when finished:

```bash
uv run poe down
```

## Data Sources

The `data/seed/` directory provides an illustrative Greater Melbourne baseline (`source="seed_dffh"` / `source="seed_csa"`) aligned to Victorian Government open data schemas for reproducible local runs. Official quarterly `.xlsx` imports (`source="dffh_xlsx"` / `source="csa_xlsx"`) take precedence and are never overwritten by re-running the seed:

- **Rental medians**: Victorian Department of Families, Fairness and Housing (DFFH) / Homes Victoria *Quarterly Rental Report* via DataVic ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Crime statistics**: Crime Statistics Agency (CSA) Victoria *Recorded Offences* ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Suburb geography & population**: Australian Bureau of Statistics (ABS) 2021 Census SAL ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full phased delivery plan.
