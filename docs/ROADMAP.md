# Suburb Scout Engineering Roadmap

Each phase finishes in a runnable, tested, and committable state.

| Phase | Focus | Key Deliverables |
|---|---|---|
| **Phase 0** | Project Bootstrap | Layered FastAPI skeleton, `uv` + `ruff` + `mypy` + `pytest` + `pre-commit`, Docker Compose (`pgvector` + Redis), `GET /health` |
| **Phase 1** | Data Pipeline | Victorian open data ingestion (CSA crime stats, DFFH rental reports, suburb boundaries), suburb scoring logic, Alembic migrations, idempotent ingestion & data quality checks |
| **Phase 2** | Production API Foundation | API key authentication (hashed storage), Redis Lua token-bucket rate limiting (`429` + `Retry-After`), RFC 9457 error responses, `structlog` JSON logging + `request_id`, `/ready` dependency checks |
| **Phase 3** | Agent Core | `LLMClient` port + Amazon Bedrock Converse & Fake adapters, Pydantic tool registry (`search_suburbs`, `get_suburb_profile`, `compare_suburbs`, `commute_time`, `score_suburb`), custom agent loop (`max_steps`, time budget, parallel tool execution, self-correction) |
| **Phase 4** | Hybrid RAG & Caching | `pgvector` + PostgreSQL full-text search with RRF fusion, Bedrock Titan Embeddings V2, 3-tier Redis caching (embeddings, exact LLM responses, external APIs), hit-rate telemetry |
| **Phase 5** | Testing & CI | Scripted FakeLLM unit tests, `testcontainers` integration tests, GitHub Actions CI (`lint -> typecheck -> test -> coverage -> container build`) |
| **Phase 6** | Observability | Per-call LLM latency, token usage, and cost tracking; CloudWatch Embedded Metric Format (EMF) metrics and dashboard |
| **Phase 7** | AWS Deployment | Terraform (S3 remote state + locking) for ECR, Lambda, API Gateway, RDS, SSM Parameter Store, Budgets, EventBridge Scheduler nightly RDS shutdown; GitHub Actions OIDC deployment |
| **Phase 8** | Evaluation | 40–60 query benchmark with SQL-computed ground truth; tool selection, parameter accuracy, task success, p50/p95 latency, cost per request, and caching/model ablation reports |
| **Phase 9** | Portfolio Polish | Final architecture diagrams, evaluation report summary, and demo walkthrough |
| **Phase 9.5** | Optional Integration | Connect frontend client to `POST /v1/chat` |
