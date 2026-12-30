# Suburb Scout Evaluation Benchmark

Suburb Scout includes a standalone 45-query evaluation harness (`eval/`) that validates tool selection, parameter extraction, constraint satisfaction, recommendation card grounding, latency percentiles, and cost/cache efficiency against live PostgreSQL data.

> **Important Note on Seed Data & Run Modes**: All baseline numbers below were measured against the illustrative 40-suburb seed dataset (`data/seed/`, not official DFFH/CSA quarterly figures) using `--mode offline` (`offline-scripted` deterministic tool-calling validation). Offline results validate the end-to-end orchestrator, SQL/RAG tools, dynamic ground-truth oracle, and caching pipeline — they are **not** live LLM accuracy scores.

## 1. Benchmark Suite (45 Queries Across 5 Categories)

| Category | Count | Tools Exercised | What Is Evaluated |
|---|---:|---|---|
| `sql_search` | 12 | `search_suburbs` | Multi-constraint filtering (`max_weekly_rent`, `max_commute_mins`, `max_crime_rate_per_100k`, `region`, `property_type` including `all`, `require_rail_or_tram`) |
| `profile_commute` | 8 | `get_suburb_profile`, `commute_time` | Single-suburb lookups, property-type rent selection, and CBD commute estimates |
| `compare_score` | 8 | `compare_suburbs`, `score_suburb` | Multi-suburb ranking across `student`, `family`, `commuter`, and `balanced` profiles (supports tied top scores) |
| `hybrid_rag` | 9 | `search_suburb_guides` + compound `search_suburbs` | Qualitative lifestyle retrieval (`pgvector` HNSW + PostgreSQL FTS + RRF) and compound RAG + SQL budget/commute intersections |
| `edge_robustness` | 8 | `search_suburbs`, `get_suburb_profile`, `score_suburb`, `commute_time` | Unsatisfiable constraints (`no_match` — must recommend zero suburbs in cards and answer text) and invalid-suburb error recovery |

## 2. Dynamic Ground-Truth Oracle & Metrics

Instead of brittle hardcoded answers, `eval/ground_truth.py` queries PostgreSQL at runtime via `SuburbRepository` and `score_suburb`:

- **Tool Selection Accuracy**: All expected tools executed with `status == "ok"` (plus a genuine error-then-recovery step for `error_recovery` cases).
- **Parameter Accuracy**: Best single matching tool call after normalizing raw arguments through the tool's Pydantic schema and `slugify_suburb`.
- **Task Success Rate**: Verifies both structured `recommendations` and final `answer` text (`Name (postcode)` presence; zero recommended suburbs for `no_match`; top-scored card matches oracle `top_slugs` for `compare_winner`; non-circular description keyword hits + hard SQL filter compliance for `rag_keywords`).
- **Card Grounding**: Every returned `SuburbRecommendation` exists in live PostgreSQL and matches `(slug, property_type)` median rent, crime rate, and CBD commute minutes.
- **Latency & Cost**: `p50` / `p95` over `total_latency_ms` and lower-bound USD cost computed via `app/domain/observability.py` (Sydney `ap-southeast-2` on-demand Bedrock Converse rates).

## 3. Offline Framework Validation Baseline (Cold vs Warm Cache Ablation)

Reproduce locally with Docker Postgres running (`uv run poe up && uv run poe migrate && uv run poe ingest && uv run poe index-guides`):

```bash
uv run poe eval
```

Measured output (`offline-scripted`, synthetic token usage modeled at `amazon.nova-micro-v1:0` Sydney pricing; latencies are indicative and vary by machine):

| Model | Pass | Tool Selection | Param Accuracy | Task Success | Card Grounding | Indicative p50 (ms) | Indicative p95 (ms) | Total Tokens | Est. Cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `amazon.nova-micro-v1:0` | cold | 100.0% | 100.0% | 100.0% | 100.0% | 11.91 | 22.68 | 44,550 | $0.002384 |
| `amazon.nova-micro-v1:0` | warm | 100.0% | 100.0% | 100.0% | 100.0% | 11.65 | 37.29 | 0 | $0.000000 |

### Cold vs Warm Cache Ablation Summary

| Model | Cold Tokens | Warm Tokens | Token Reduction | Cold Cost (USD) | Warm Cost (USD) | Cost Reduction | Warm LLM Cache Hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| `amazon.nova-micro-v1:0` | 44,550 | 0 | 100.0% | $0.002384 | $0.000000 | 100.0% | 96 |

## 4. Running Live Amazon Bedrock & Model Ablations

With valid AWS credentials and Bedrock model access in `ap-southeast-2`, run live inference and multi-model comparisons:

```bash
# Single model with Cold vs Warm cache ablation
uv run python -m eval.runner --mode bedrock --models amazon.nova-micro-v1:0 --ablation-cache

# Multi-model comparison (e.g. Nova Micro vs Nova Lite)
uv run python -m eval.runner --mode bedrock --models amazon.nova-micro-v1:0,amazon.nova-lite-v1:0 --ablation-cache
```

### Live Run Caveats & Cost Notes

- **Unmeasured Cost Ballpark**: One 45-query `amazon.nova-micro-v1:0` Cold+Warm run is an unmeasured ballpark of roughly `$0.01–$0.02 USD` (real prompts include the system prompt, six JSON tool schemas, and tool result rows, using more tokens than the synthetic offline pass). Check `MODEL_PRICING_USD_PER_1M` in [app/domain/observability.py](../app/domain/observability.py) for per-model Sydney rates before running larger models such as `amazon.nova-pro-v1:0`.
- **Retrieval & Commute Scope**: `--mode bedrock` still uses the local hash embedding client and baseline commute provider in `eval/runner.py`, so it evaluates live LLM reasoning/tool-calling rather than Titan Embeddings V2 or live PTV APIs.
- **Exit Code**: Live Bedrock runs always exit `0` so partial reports are preserved; inspect the `## Failed Cases` section in the generated Markdown report (`eval/results/latest.md`, gitignored).
