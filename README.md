# Suburb Scout

[![CI](https://github.com/vivalavidax123/suburb-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/vivalavidax123/suburb-scout/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![PostgreSQL pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791)
![Terraform](https://img.shields.io/badge/Terraform-1.17-7B42BC)

Production-style AWS-hosted Python/FastAPI LLM Agent backend for Greater Melbourne rental suburb recommendations.

Users describe housing preferences in natural language (weekly rent budget, CBD commute time, safety, and neighbourhood vibe), and a bounded multi-step tool-calling agent orchestrates parameterized PostgreSQL analytics, `pgvector` + full-text hybrid RAG retrieval, public-transport lookups, and three-tier Redis caching to return grounded suburb recommendations with transparent per-step traces and cost telemetry.

## High-Level Architecture

```mermaid
flowchart LR
    Client["Client"] --> API["FastAPI (/v1/suburbs, /v1/chat)"]
    API --> Auth["SHA-256 X-API-Key + Redis Lua Rate Limiter"]
    API --> Agent["Bounded Multi-Step AgentOrchestrator"]
    Agent --> Bedrock["Amazon Bedrock Converse (CachingLLMClient)"]
    Agent --> Tools["6 Pydantic-Validated Grounded Tools"]
    Tools --> PG["PostgreSQL 16 + pgvector HNSW + GIN FTS"]
    Tools --> Cache["3-Tier Fail-Open Redis Cache"]
    API --> EMF["CloudWatch EMF Telemetry"]
```

For full sequence diagrams, architectural trade-offs, and AWS deployment preconditions, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Engineering Highlights

| Area | Implementation |
|---|---|
| **Architecture** | Strict inward-pointing Ports & Adapters (`api -> services -> domain <- repositories`) with zero framework imports in `app/domain/`. |
| **Data Pipeline** | Alembic migrations, idempotent upsert with official-over-seed precedence (DFFH `.xlsx` / CSA `.xlsx` never overwritten by seed CSVs), and ingestion quality gates. |
| **API Production Hardening** | SHA-256 hashed `X-API-Key` auth, atomic Redis Lua token-bucket rate limiter (`429` + `Retry-After`, fail-closed `503`), RFC 9457 `application/problem+json` errors, and pure ASGI `X-Request-ID` middleware. |
| **Bounded Agent & Grounding** | Hand-written multi-step loop (`max_steps`, `22s` total budget, `5s` per-tool timeout, parallel tool execution, self-correction) with zero-hallucination structured recommendation cards. |
| **Hybrid RAG & 3-Tier Cache** | `pgvector` HNSW cosine search + single-stemmed OR-semantics PostgreSQL FTS fused via RRF (`k=60`) with graceful FTS-only fallback; Fail-Open Redis caching across embeddings (7d), exact LLM responses (1h), and 15m-bucketed PTV commutes. |
| **Observability** | Per-call Sydney (`ap-southeast-2`) Bedrock USD cost estimates in `/v1/chat`, low-cardinality CloudWatch EMF JSON synchronized with `structlog`, and a cross-validated 24-column [CloudWatch Dashboard](infra/cloudwatch/dashboard.json). |
| **IaC & CI/CD** | Modular Terraform (`infra/terraform/`) for S3 native-lock state, ECR, Lambda Web Adapter container, API Gateway HTTP API, TLS-enforced RDS + nightly EventBridge Scheduler stop, and GitHub Actions OIDC deploys; 5-job GitHub Actions CI (`ruff`, `mypy --strict`, 147 unit tests with 80% enforced coverage gate / ~85% measured, 12 real Postgres+Redis integration tests, container `/health` smoke test, and `terraform validate`). |
| **Evaluation Harness** | 45-query Melbourne benchmark (`eval/`) with dynamic SQL/domain ground-truth oracle, Cold-vs-Warm cache ablation, and multi-model Bedrock ablation support. |

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, Mermaid diagrams, and engineering trade-offs
- [docs/EVALUATION.md](docs/EVALUATION.md) — 45-query benchmark methodology, offline baseline, and live Bedrock commands
- [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md) — Step-by-step zero-PII local walkthrough (`curl` examples, `401`/`429`, `poe eval`)
- [docs/ROADMAP.md](docs/ROADMAP.md) — Phased delivery roadmap and status

## Local Quick Start

### Prerequisites

- Python 3.13 (managed automatically by [`uv`](https://docs.astral.sh/uv/))
- Docker Desktop (for local PostgreSQL `pgvector` and Redis)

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

Verify endpoints (see [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md) for full examples including `429` rate limiting and Bedrock `/v1/chat` notes):

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl -H "X-API-Key: <your-api-key>" "http://127.0.0.1:8000/v1/suburbs?max_commute_mins=25&limit=5"
curl -H "X-API-Key: <your-api-key>" http://127.0.0.1:8000/v1/suburbs/carlton-north
```

### Quality Checks & Evaluation

```bash
uv run poe lint              # ruff check + format check
uv run poe typecheck         # mypy --strict across app, tests, and eval
uv run poe test              # fast unit tests (no Docker required)
uv run poe test-cov          # unit tests with coverage report and 80% gate
uv run poe test-integration  # PostgreSQL (pgvector) + Redis integration tests
uv run poe eval              # 45-query offline evaluation & Cold/Warm cache ablation
uv run poe check             # run lint + typecheck + unit tests
```

### Container Build (Local & AWS Lambda)

```bash
docker build -t suburb-scout:local .
docker run --rm -p 8000:8000 suburb-scout:local
curl http://127.0.0.1:8000/health
```

The multi-stage [Dockerfile](Dockerfile) includes AWS Lambda Web Adapter (`/opt/extensions/lambda-adapter`), which stays inert during local `docker run` and translates API Gateway HTTP API v2 proxy events on AWS Lambda with zero application code changes.

Stop local containers when finished:

```bash
uv run poe down
```

## Data Sources

The `data/seed/` directory provides an illustrative 40-suburb Greater Melbourne baseline (`source="seed_dffh"` / `source="seed_csa"`) aligned to Victorian Government open data schemas for reproducible local runs. Official quarterly `.xlsx` imports (`source="dffh_xlsx"` / `source="csa_xlsx"`) take precedence and are never overwritten by re-running the seed:

- **Rental medians**: Victorian Department of Families, Fairness and Housing (DFFH) / Homes Victoria *Quarterly Rental Report* via DataVic ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Crime statistics**: Crime Statistics Agency (CSA) Victoria *Recorded Offences* ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Suburb metadata & population**: Australian Bureau of Statistics (ABS) 2021 Census SAL ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
