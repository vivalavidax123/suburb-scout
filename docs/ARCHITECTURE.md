# Suburb Scout Architecture

Suburb Scout is an AWS-targeted Python/FastAPI backend that combines deterministic PostgreSQL analytics, `pgvector` hybrid retrieval, three-tier Redis caching, and a bounded multi-step Amazon Bedrock tool-calling agent to recommend Greater Melbourne rental suburbs.

## 1. Layered Codebase Structure

Dependencies point strictly inward (`api -> services -> domain <- repositories`):

```mermaid
flowchart TD
    Client["HTTP Client / Frontend"] --> API["app/api/ (FastAPI routes, ASGI middleware, RFC 9457 errors)"]
    API --> Services["app/services/ (AgentOrchestrator, ToolRegistry, Ingestion, Indexing)"]
    Services --> Domain["app/domain/ (Pure models, scoring, RRF, cache keys, cost table, Protocols)"]
    Services --> Repos["app/repositories/ (PostgreSQL + pgvector, Redis, Bedrock, PTV, CloudWatch EMF)"]
    Repos --> Domain
```

- **`app/domain/`**: Framework-free domain entities (`PropertyType`, `ScoringProfile`, `SuburbMetricsInput`), pure business logic (`score_suburb`, `reciprocal_rank_fusion`, SHA-256 cache key builders, Sydney Bedrock pricing table), and `Protocol` ports (`LLMClient`, `EmbeddingClient`, `CommuteProvider`, `CacheStore`, `RateLimiter`, `MetricsEmitter`).
- **`app/services/`**: Orchestration and domain workflows — bounded multi-step `AgentOrchestrator`, Pydantic-validated `ToolRegistry` (6 grounded tools), idempotent DFFH/CSA data ingestion with quality gates, and suburb guide indexing.
- **`app/repositories/`**: Concrete infrastructure adapters — SQLAlchemy ORM & PostgreSQL `pgvector` HNSW + GIN FTS repositories, atomic Redis Lua token-bucket rate limiter, Fail-Open 3-tier cache decorators, Amazon Bedrock Converse & Titan Embeddings V2 clients, PTV v3 commute adapter, and CloudWatch EMF stdout emitter.
- **`app/api/`**: FastAPI routers (`/health`, `/ready`, `/v1/suburbs`, `/v1/suburbs/{slug}`, `/v1/chat`), pure ASGI `RequestContextMiddleware` (`X-Request-ID` propagation + HTTP EMF), SHA-256 `X-API-Key` authentication, and RFC 9457 (`application/problem+json`) error mapping.

## 2. Agent Execution & Grounding Flow (`POST /v1/chat`)

```mermaid
sequenceDiagram
    participant C as Client
    participant MW as ASGI Middleware + Auth
    participant RL as Redis Lua Rate Limiter
    participant OR as AgentOrchestrator
    participant LLM as CachingLLMClient (Bedrock)
    participant TR as ToolRegistry (6 Tools)
    participant DB as PostgreSQL (SQL + pgvector)

    C->>MW: POST /v1/chat (X-API-Key)
    MW->>RL: Atomic token-bucket check
    RL-->>MW: Allowed + X-RateLimit-* headers
    MW->>OR: run(message, profile, property_type)
    loop Up to agent_max_steps within 22s budget
        OR->>LLM: converse(messages, system_prompt, tool_specs)
        LLM-->>OR: tool_calls or final answer
        opt Tool calls returned
            OR->>TR: Execute tool batch in parallel (per-tool 5s timeout)
            TR->>DB: Parameterized SQL / Hybrid pgvector + FTS
            DB-->>TR: Verified Melbourne suburb rows
            TR-->>OR: Grounded payloads + traces
        end
    end
    OR-->>C: Answer + grounded recommendation cards + trace + USD cost
```

- **Zero-Hallucination Card Grounding**: Recommendation cards in `ChatResponse.recommendations` are assembled exclusively from non-error tool payloads captured during the run. Suburbs invented in free-form LLM text that never appeared in a tool output are omitted from structured cards.
- **Bounded Execution**: Enforces `agent_max_steps` (default `5`), total time budget (`22s`, safely under API Gateway HTTP API's `30s` ceiling), and per-tool timeouts (`5s`) using non-blocking thread pool shutdown (`wait=False`).

## 3. Hybrid RAG & Three-Tier Caching

1. **Hybrid Retrieval (`search_suburb_guides`)**:
   - Qualitative suburb guides (deliberately excluding rent/crime figures that could drift) are stored in `suburb_documents` with `Vector(1024)` + HNSW cosine index (`ix_suburb_documents_embedding_hnsw`) and a persisted `tsvector` column + GIN index.
   - Query embeddings are computed **before** opening a DB session (protecting the small serverless connection pool). On embedding service outage (`ServiceUnavailableError`), the tool degrades gracefully to single-stemmed OR-semantics PostgreSQL full-text search.
   - Vector and full-text candidate pools (`>= 20`) are fused via Reciprocal Rank Fusion (`k=60`) and joined with live latest-quarter rent and crime metrics.
2. **Three-Tier Fail-Open Redis Cache**:
   - **Tier 1 (Embeddings)**: `emb:{model_id}:{sha256}` (TTL 7 days).
   - **Tier 2 (Exact LLM Responses)**: `llm:{model_id}:{sha256}` (TTL 1 hour, exact match only — `$500` and `$550` never collide; truncated `max_tokens` responses are never cached; cache hits report `TokenUsage(0, 0)` and `$0.0` cost).
   - **Tier 3 (External PTV Commute)**: `ptv:{slug}:cbd:{15m_utc_bucket}` (TTL 15 minutes; skips `baseline_db` fallbacks and skips wrapping when PTV credentials are absent).

## 4. Target AWS Cloud Topology (Validated IaC — Not Yet Applied)

All infrastructure under `infra/terraform/` is validated via `terraform fmt -check` and `terraform validate` in CI, and is ready to deploy when needed (not yet applied to a live AWS environment):

```mermaid
flowchart LR
    APIGW["API Gateway HTTP API v2"] --> Lambda["AWS Lambda Container (x86_64 + Lambda Web Adapter)"]
    Lambda --> SSM["SSM Parameter Store (/suburb-scout/prod/*)"]
    Lambda --> Bedrock["Amazon Bedrock (Nova Micro + Titan Embed V2)"]
    Lambda --> RDS["RDS PostgreSQL 16 (db.t4g.micro, pgvector, force_ssl=1)"]
    Lambda --> Redis["External TLS Redis (Upstash rediss://)"]
    Lambda --> CW["CloudWatch Logs (14d) -> EMF Dashboard"]
    Sched["EventBridge Scheduler (23:00 Melbourne)"] --> RDS
    GHA["GitHub Actions OIDC"] --> ECR["Amazon ECR (keep last 5 images)"]
    GHA --> Lambda
```

### Deployment Preconditions & Explicit Trade-Offs

| Decision | Chosen Design | Trade-Off & Production Alternative |
|---|---|---|
| **Lambda-to-RDS Networking** | Lambda outside VPC + RDS `publicly_accessible = true`, `rds.force_ssl = 1`, 32-char SSM password, fail-closed SG (`allowed_db_cidrs = []` default) | Saves `~$38/month` NAT Gateway + VPC endpoint charges for a portfolio deployment. Because non-VPC Lambda has no fixed egress IP, enabling DB access requires opening `allowed_db_cidrs` deliberately. Enterprise production should move Lambda + RDS into private subnets with VPC interface endpoints (`bedrock-runtime`, `ssm`) and PrivateLink Redis. |
| **Redis Secret Wiring** | SSM `/suburb-scout/prod/redis_url` initialized to `rediss://placeholder.invalid:6379/0` with `ignore_changes = [value]` | Must be updated out-of-band with a real Upstash `rediss://...` URI before live traffic; invalid placeholder triggers clean `503` rather than `500`. |
| **Nightly RDS Shutdown** | EventBridge Scheduler stops RDS at `23:00 Australia/Melbourne` (no auto-start) | Eliminates idle RDS compute hours; requires manual `aws rds start-db-instance` before live demos (`connect_timeout=5` ensures stopped DB fails fast with `503`). |
| **AWS Budgets** | Optional in Terraform (`create_monthly_budget = false` default) | Prevents duplicating an existing console budget; enable via `terraform.tfvars` if provisioning in a fresh AWS environment. |
| **Cache vs Rate-Limiter Failure Policy** | Cache decorators **Fail-Open**; rate limiter **Fail-Closed** (`503`) | Redis outage degrades gracefully to origin calls for caching, while still blocking unbounded LLM spend on `/v1/chat`. |
| **Data Ingestion Precedence** | Official DFFH/CSA `.xlsx` rows (`dffh_xlsx`/`csa_xlsx`) are never overwritten by seed CSVs (`seed_dffh`/`seed_csa`) | Guarantees safe, idempotent re-runs of `uv run poe ingest` without clobbering official quarterly imports. |
