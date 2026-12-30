"""CLI runner for 45-query Melbourne suburb evaluation and Cold/Warm/Model ablations."""

import argparse
import contextlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select

from app.config import get_settings
from app.domain.agent import (
    LLMClient,
    LLMMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from app.domain.models import PropertyType, ScoringProfile
from app.domain.normalization import slugify_suburb
from app.repositories.cache import (
    CacheMetrics,
    CachingEmbeddingClient,
    CachingLLMClient,
    InMemoryCacheStore,
)
from app.repositories.commute import BaselineCommuteProvider
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.embeddings import DeterministicHashEmbeddingClient
from app.repositories.llm_bedrock import BedrockConverseClient
from app.repositories.orm import SuburbORM
from app.repositories.rag_repo import SuburbDocumentRepository
from app.services.agent import AgentOrchestrator, AgentRunResult
from app.services.tools import (
    CompareSuburbsArgs,
    ScoreSuburbArgs,
    SearchSuburbGuidesArgs,
    SearchSuburbsArgs,
    SuburbLookupArgs,
    SuburbProfileArgs,
    build_suburb_tools,
)
from eval.ground_truth import compute_ground_truth, load_suburb_snapshots
from eval.metrics import (
    CacheAblationDelta,
    CachePassStats,
    CaseEvaluation,
    CaseSpec,
    EvalRunSummary,
    ExpectedGroundTruth,
    NormalizedToolCall,
    SuburbSnapshot,
    aggregate_run,
    compute_cache_ablation,
    evaluate_case,
)
from eval.report import render_json_report, render_markdown_report

DEFAULT_DATASET_PATH = Path("eval/dataset.json")
DEFAULT_OUTPUT_DIR = Path("eval/results")
OFFLINE_MODEL_ID = "amazon.nova-micro-v1:0"

TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "search_suburbs": SearchSuburbsArgs,
    "get_suburb_profile": SuburbProfileArgs,
    "score_suburb": ScoreSuburbArgs,
    "compare_suburbs": CompareSuburbsArgs,
    "commute_time": SuburbLookupArgs,
    "search_suburb_guides": SearchSuburbGuidesArgs,
}


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load the JSON evaluation dataset."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Evaluation dataset must be a JSON list of cases.")
    return [dict(item) for item in raw]


def normalize_tool_arguments(tool_name: str, raw_args: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize tool arguments using the tool's Pydantic model and canonical suburb slugs."""
    model_cls = TOOL_ARG_MODELS.get(tool_name)
    if model_cls is None:
        return dict(raw_args)
    try:
        parsed = model_cls.model_validate(dict(raw_args))
        normalized = parsed.model_dump(mode="json")
    except ValidationError:
        normalized = dict(raw_args)

    if isinstance(normalized.get("suburb"), str) and normalized["suburb"].strip():
        with contextlib.suppress(ValueError):
            normalized["suburb"] = slugify_suburb(normalized["suburb"])
    if isinstance(normalized.get("suburbs"), list):
        slugs: list[str] = []
        for item in normalized["suburbs"]:
            try:
                slugs.append(slugify_suburb(str(item)))
            except ValueError:
                slugs.append(str(item))
        normalized["suburbs"] = slugs
    return normalized


class ScriptedEvalLLMClient:
    """Deterministic offline LLMClient executing planned tool steps and grounding real outputs."""

    def __init__(
        self,
        *,
        case_scripts: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]],
        model_id: str = OFFLINE_MODEL_ID,
    ) -> None:
        self._scripts_by_query = case_scripts
        self._model_id = model_id

    def _build_answer_from_messages(self, messages: Sequence[LLMMessage]) -> str:
        tool_batches: list[list[dict[str, Any]]] = []
        for msg in messages:
            for tr in msg.tool_results:
                if tr.is_error:
                    continue
                batch: list[dict[str, Any]] = []
                if isinstance(tr.content.get("suburbs"), list):
                    batch.extend(item for item in tr.content["suburbs"] if isinstance(item, dict))
                elif isinstance(tr.content.get("suburb"), dict):
                    batch.append(tr.content["suburb"])
                if batch:
                    tool_batches.append(batch)

        if not tool_batches:
            return "No Melbourne suburbs match those exact constraints in the database."

        # For compound multi-tool queries (e.g. search_suburb_guides + search_suburbs),
        # intersect returned suburb sets when non-empty so hard constraints are honoured.
        selected = tool_batches[-1]
        if len(tool_batches) >= 2:
            sets = [{str(s["slug"]) for s in b if "slug" in s} for b in tool_batches]
            common = set.intersection(*sets)
            if common:
                selected = [s for s in tool_batches[0] if str(s.get("slug")) in common]

        # Sort by score descending when scores are present (compare_suburbs / score_suburb).
        if any(isinstance(s.get("score"), dict) for s in selected):
            selected = sorted(
                selected,
                key=lambda s: float((s.get("score") or {}).get("overall", 0.0)),
                reverse=True,
            )

        formatted: list[str] = []
        seen: set[str] = set()
        for item in selected[:5]:
            slug = str(item.get("slug", ""))
            name = str(item.get("name", ""))
            postcode = str(item.get("postcode", ""))
            if slug and name and postcode and slug not in seen:
                seen.add(slug)
                formatted.append(f"{name} ({postcode})")

        if not formatted:
            return "No Melbourne suburbs match those exact constraints in the database."
        if len(formatted) == 1:
            return f"Recommended suburb: {formatted[0]}."
        return f"Top pick: {formatted[0]}. Other grounded matches: {', '.join(formatted[1:])}."

    def converse(
        self,
        *,
        messages: Sequence[LLMMessage],
        system_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> LLMResponse:
        del system_prompt, tools, max_tokens, temperature
        user_query = next((m.text or "" for m in messages if m.role == "user" and m.text), "")
        script_steps = self._scripts_by_query.get(user_query, ())
        completed_assistant_turns = sum(1 for m in messages if m.role == "assistant")

        if completed_assistant_turns < len(script_steps):
            step_calls = script_steps[completed_assistant_turns]
            calls = tuple(
                ToolCall(
                    tool_use_id=f"eval-s{completed_assistant_turns + 1}-c{idx + 1}",
                    name=str(call["name"]),
                    arguments=dict(call.get("arguments", {})),
                )
                for idx, call in enumerate(step_calls)
            )
            return LLMResponse(
                text="",
                tool_calls=calls,
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=320, output_tokens=55),
                model_id=self._model_id,
                latency_ms=1.0,
            )

        return LLMResponse(
            text=self._build_answer_from_messages(messages),
            tool_calls=(),
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=480, output_tokens=85),
            model_id=self._model_id,
            latency_ms=1.0,
        )


def _run_pass(
    *,
    cases_raw: Sequence[dict[str, Any]],
    ground_truths: Mapping[str, ExpectedGroundTruth],
    snapshots: Mapping[str, SuburbSnapshot],
    orchestrator: AgentOrchestrator,
    cache_metrics: CacheMetrics | None,
    run_mode: str,
    model_id: str,
    pass_label: str,
    synthetic_tokens: bool,
) -> EvalRunSummary:
    before_snap = cache_metrics.snapshot() if cache_metrics is not None else None
    evaluations: list[CaseEvaluation] = []

    for item in cases_raw:
        case_spec = CaseSpec(
            id=str(item["id"]),
            category=str(item["category"]),
            query=str(item["query"]),
            profile=str(item.get("profile", "balanced")),
            property_type=str(item.get("property_type", "1br_flat")),
            expected_tools=tuple(str(t) for t in item.get("expected_tools", [])),
            expected_params=dict(item.get("expected_params", {})),
        )
        gt = ground_truths[case_spec.id]
        try:
            result: AgentRunResult = orchestrator.run(
                message=case_spec.query,
                profile=ScoringProfile(case_spec.profile),
                property_type=PropertyType(case_spec.property_type),
            )
            normalized_calls = [
                NormalizedToolCall(
                    tool_name=tc.tool_name,
                    arguments=normalize_tool_arguments(tc.tool_name, tc.arguments),
                    status=tc.status,
                )
                for step in result.trace
                for tc in step.tool_calls
            ]
            evaluations.append(
                evaluate_case(
                    case=case_spec,
                    ground_truth=gt,
                    run_result=result,
                    normalized_calls=normalized_calls,
                    snapshots=snapshots,
                )
            )
        except Exception as exc:
            evaluations.append(
                CaseEvaluation(
                    case_id=case_spec.id,
                    category=case_spec.category,
                    tool_selection_ok=False,
                    parameter_accuracy=0.0,
                    task_success=False,
                    card_grounding_ok=False,
                    latency_ms=0.0,
                    steps=0,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost_usd=0.0,
                    pricing_known=True,
                    stopped_reason="error",
                    recommended_slugs=(),
                    error=f"{type(exc).__name__}: {exc}",
                    failure_notes=(f"exception={type(exc).__name__}",),
                )
            )

    pass_cache_stats: CachePassStats | None = None
    if cache_metrics is not None and before_snap is not None:
        after_snap = cache_metrics.snapshot()
        pass_cache_stats = CachePassStats(
            llm_hits=after_snap["llm"].hits - before_snap["llm"].hits,
            llm_misses=after_snap["llm"].misses - before_snap["llm"].misses,
            embedding_hits=after_snap["embedding"].hits - before_snap["embedding"].hits,
            embedding_misses=after_snap["embedding"].misses - before_snap["embedding"].misses,
        )

    return aggregate_run(
        run_mode=run_mode,
        model_id=model_id,
        pass_label=pass_label,
        synthetic_tokens=synthetic_tokens,
        cases=evaluations,
        cache_stats=pass_cache_stats,
    )


def run_benchmark(
    *,
    mode: str = "offline",
    models: Sequence[str] | None = None,
    ablation_cache: bool = False,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    limit: int | None = None,
) -> tuple[list[EvalRunSummary], list[CacheAblationDelta]]:
    """Run the evaluation suite against PostgreSQL and return summaries + cache ablations."""
    settings = get_settings()
    cases_raw = load_dataset(dataset_path)
    if limit is not None and limit > 0:
        cases_raw = cases_raw[:limit]

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    try:
        # Offline mode ALWAYS uses local deterministic embedding & baseline commute.
        embedding_base = DeterministicHashEmbeddingClient(dimensions=settings.embedding_dimensions)
        commute_provider = BaselineCommuteProvider()

        # Preflight + dynamic SQL ground truth in a closed session BEFORE running the agent.
        with session_factory() as session:
            suburb_count = int(session.scalar(select(func.count(SuburbORM.id))) or 0)
            if suburb_count == 0:
                raise RuntimeError("No suburbs found in PostgreSQL. Run 'uv run poe ingest' first.")
            doc_count = SuburbDocumentRepository(session).count_for_model(embedding_base.model_id)
            if doc_count == 0:
                raise RuntimeError(
                    f"No suburb guides indexed for {embedding_base.model_id!r}. "
                    "Run 'uv run poe index-guides' first."
                )
            snapshots = load_suburb_snapshots(session)
            ground_truths = {
                str(item["id"]): compute_ground_truth(
                    session,
                    dict(item["ground_truth_spec"]),
                    default_profile=ScoringProfile(str(item.get("profile", "balanced"))),
                    default_property_type=PropertyType(str(item.get("property_type", "1br_flat"))),
                )
                for item in cases_raw
            }

        target_models = (
            [OFFLINE_MODEL_ID] if mode == "offline" else list(models or [settings.bedrock_model_id])
        )
        case_scripts = {str(item["query"]): item.get("offline_script", []) for item in cases_raw}

        all_runs: list[EvalRunSummary] = []
        all_ablations: list[CacheAblationDelta] = []

        for model_id in target_models:
            cache_store = InMemoryCacheStore()
            cache_metrics = CacheMetrics()

            base_llm: LLMClient
            if mode == "offline":
                base_llm = ScriptedEvalLLMClient(case_scripts=case_scripts, model_id=model_id)
                run_mode = "offline-scripted"
                synthetic = True
            else:
                base_llm = BedrockConverseClient(
                    model_id=model_id,
                    region_name=settings.aws_region,
                    profile_name=settings.aws_profile,
                )
                run_mode = f"bedrock:{model_id}"
                synthetic = False

            cached_llm = CachingLLMClient(
                base_llm,
                cache_store,
                model_id=model_id,
                ttl_secs=settings.cache_llm_ttl_secs,
                metrics=cache_metrics,
            )
            cached_embed = CachingEmbeddingClient(
                embedding_base,
                cache_store,
                ttl_secs=settings.cache_embedding_ttl_secs,
                metrics=cache_metrics,
            )
            registry = build_suburb_tools(
                session_factory,
                commute_provider,
                embedding_client=cached_embed,
            )
            orchestrator = AgentOrchestrator(
                llm_client=cached_llm,
                tool_registry=registry,
                max_steps=settings.agent_max_steps,
                time_budget_secs=settings.agent_time_budget_secs,
                tool_timeout_secs=settings.agent_tool_timeout_secs,
                max_tokens=settings.bedrock_max_tokens,
            )

            # Pass 1 (Cold): populates the empty InMemoryCacheStore.
            cold_summary = _run_pass(
                cases_raw=cases_raw,
                ground_truths=ground_truths,
                snapshots=snapshots,
                orchestrator=orchestrator,
                cache_metrics=cache_metrics,
                run_mode=run_mode,
                model_id=model_id,
                pass_label="cold" if ablation_cache else "single",
                synthetic_tokens=synthetic,
            )
            all_runs.append(cold_summary)

            if ablation_cache:
                # Pass 2 (Warm): repeats the exact same cases against the warmed store.
                warm_summary = _run_pass(
                    cases_raw=cases_raw,
                    ground_truths=ground_truths,
                    snapshots=snapshots,
                    orchestrator=orchestrator,
                    cache_metrics=cache_metrics,
                    run_mode=run_mode,
                    model_id=model_id,
                    pass_label="warm",
                    synthetic_tokens=synthetic,
                )
                all_runs.append(warm_summary)
                all_ablations.append(compute_cache_ablation(cold_summary, warm_summary))

        return all_runs, all_ablations
    finally:
        engine.dispose()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 45-query Melbourne suburb evaluation benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "bedrock"),
        default="offline",
        help="Evaluation mode: deterministic offline script (default) or live Amazon Bedrock.",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated Bedrock model IDs for multi-model ablation (bedrock mode only).",
    )
    parser.add_argument(
        "--ablation-cache",
        action="store_true",
        help="Run Cold + Warm passes over an isolated cache store to measure cache savings.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write latest.json and latest.md reports.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of cases to run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the evaluation suite and writing JSON + Markdown reports."""
    args = _build_parser().parse_args(argv)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()] or None
    if args.mode == "offline" and model_list:
        raise SystemExit("--models is only supported with --mode bedrock.")

    runs, ablations = run_benchmark(
        mode=args.mode,
        models=model_list,
        ablation_cache=bool(args.ablation_cache),
        dataset_path=args.dataset,
        limit=args.limit,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "latest.json"
    md_path = args.output_dir / "latest.md"
    json_path.write_text(
        render_json_report(runs=runs, cache_ablations=ablations),
        encoding="utf-8",
    )
    md_text = render_markdown_report(runs=runs, cache_ablations=ablations)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Reports written to {json_path} and {md_path}")

    if args.mode == "offline":
        for run in runs:
            if (
                run.failed_exceptions > 0
                or run.task_success_rate < 1.0
                or run.card_grounding_rate < 1.0
                or run.tool_selection_rate < 1.0
            ):
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
