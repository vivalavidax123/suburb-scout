# Suburb Scout Engineering Roadmap

Each phase finishes in a runnable, tested, and committable state.

| Phase | Focus | Status | Key Deliverables |
|---|---|---|---|
| **Phase 0** | Project Bootstrap | Done | Layered FastAPI skeleton, `uv` + `ruff` + `mypy --strict` + `pytest` + `pre-commit`, Docker Compose (`pgvector` + Redis), `GET /health` |
| **Phase 1** | Data Pipeline | Done | Illustrative 40-suburb Melbourne seed metadata + official DFFH/CSA `.xlsx` parsers, suburb scoring logic, Alembic migrations, idempotent ingestion with official-over-seed precedence & data quality gates |
| **Phase 2** | Production API Foundation | Done | API key authentication (SHA-256 hashed storage), atomic Redis Lua token-bucket rate limiting (`429` + `Retry-After`, fail-closed `503`), RFC 9457 error responses, `structlog` JSON logging + `X-Request-ID`, `GET /ready`, `GET /v1/suburbs*` |
| **Phase 3** | Agent Core | Done | `LLMClient` & `CommuteProvider` ports, Amazon Bedrock Converse & Fake adapters, Pydantic tool registry (`search_suburbs`, `get_suburb_profile`, `compare_suburbs`, `commute_time`, `score_suburb`), bounded agent loop (`max_steps`, time budget, parallel tool execution, self-correction), `POST /v1/chat` |
| **Phase 4** | Hybrid RAG & Caching | Done | `pgvector` HNSW + single-stemmed PostgreSQL GIN full-text search with RRF fusion, Bedrock Titan Embeddings V2 + local hash adapter, `search_suburb_guides` tool with FTS fallback, 3-tier Fail-Open Redis caching (embeddings, exact LLM responses, 15m-bucketed PTV commute) |
| **Phase 5** | Testing & CI | Done | Scripted `FakeLLM` HTTP contract & dependency-wiring scenarios, `pytest-cov` 80% gate, multi-stage non-root `Dockerfile`, 4-job GitHub Actions CI with `pgvector` + Redis service containers |
| **Phase 6** | Observability | Done | Per-call Sydney (`ap-southeast-2`) Bedrock USD cost estimates, low-cardinality CloudWatch EMF JSON synchronized with `structlog`, and cross-validated 24-column CloudWatch Dashboard JSON template |
| **Phase 7** | AWS Deployment | 7A Done / 7B Deferred | **7A (Done)**: Modular Terraform IaC (`bootstrap` S3 native-lock state, `network_db`, `api_lambda`, `github_oidc`, `envs/prod`), Lambda Web Adapter container, optional SSM cold-start loader, GitHub Actions OIDC deploy workflow, and `terraform-validate` CI job. **7B (Optional)**: Live `terraform apply` to AWS deferred until deployment. |
| **Phase 8** | Evaluation | Harness & Offline Baseline Done | 45-query Melbourne benchmark (`eval/`) with dynamic SQL/domain ground truth, offline Cold-vs-Warm cache ablation baseline, and live Bedrock multi-model ablation runner (live model ablation not yet run) |
| **Phase 9** | Portfolio Polish | Done | [docs/ARCHITECTURE.md](ARCHITECTURE.md), [docs/EVALUATION.md](EVALUATION.md), [docs/DEMO_WALKTHROUGH.md](DEMO_WALKTHROUGH.md), and polished [README.md](../README.md) |
| **Phase 9.5** | Optional Integration | Optional | Connect frontend client to `POST /v1/chat` |
