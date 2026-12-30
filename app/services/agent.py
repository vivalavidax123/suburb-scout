"""Bounded multi-step agent loop with parallel tool execution and grounded outputs."""

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any

from app.domain.agent import (
    LLMClient,
    LLMMessage,
    LLMResponse,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from app.domain.errors import ServiceUnavailableError
from app.domain.models import PropertyType, ScoringProfile
from app.domain.observability import estimate_llm_cost
from app.services.tools import ToolRegistry

_MIN_SYNTHESIS_BUDGET_SECS = 2.0
_MAX_RECOMMENDATIONS = 5


@dataclass(frozen=True, slots=True)
class ToolCallTrace:
    """Execution record for a single tool invocation within a step."""

    tool_name: str
    arguments: dict[str, Any]
    status: str
    duration_ms: float


@dataclass(frozen=True, slots=True)
class AgentStepTrace:
    """Telemetry for one LLM round-trip and its associated tool executions."""

    step: int
    tool_calls: tuple[ToolCallTrace, ...]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class SuburbRecommendation:
    """Structured suburb recommendation strictly grounded in tool outputs."""

    slug: str
    name: str
    postcode: str
    state: str
    property_type: str | None
    median_weekly_rent: int | None
    crime_rate_per_100k: float | None
    cbd_commute_mins: int
    overall_score: float | None


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Final output returned by AgentOrchestrator.run()."""

    answer: str
    recommendations: tuple[SuburbRecommendation, ...]
    trace: tuple[AgentStepTrace, ...]
    model_id: str
    steps: int
    total_input_tokens: int
    total_output_tokens: int
    total_latency_ms: float
    stopped_reason: str
    estimated_cost_usd: float = 0.0
    pricing_known: bool = True


def _build_system_prompt(profile: ScoringProfile, property_type: PropertyType) -> str:
    return (
        "You are Suburb Scout, a Melbourne rental suburb advisor.\n"
        f"Default user profile: {profile.value}. Default property_type: {property_type.value}.\n"
        "Rules:\n"
        "1. Always use the provided tools to retrieve real Melbourne suburb metrics "
        "before recommending.\n"
        "2. Never invent rent figures, crime rates, postcodes, or commute times.\n"
        "3. If a tool returns an error, adjust your arguments and retry once if helpful.\n"
        "4. Present concise, grounded recommendations citing exact weekly rent, crime rate "
        "per 100k, CBD commute minutes, and suitability score when available.\n"
        "5. Format each recommended suburb as 'Name (postcode)' (for example, "
        "'Carlton North (3054)' or 'Melbourne (3000)')."
    )


def _extract_suburbs_from_payload(
    payload: dict[str, Any],
    grounded: dict[str, SuburbRecommendation],
) -> None:
    """Collect tool-verified suburb snapshots for zero-hallucination recommendation cards."""
    candidates: list[dict[str, Any]] = []
    if isinstance(payload.get("suburbs"), list):
        candidates.extend(item for item in payload["suburbs"] if isinstance(item, dict))
    if isinstance(payload.get("suburb"), dict):
        candidates.append(payload["suburb"])

    for item in candidates:
        slug = item.get("slug")
        name = item.get("name")
        postcode = item.get("postcode")
        state = item.get("state")
        commute_mins = item.get("cbd_commute_mins")
        if not (
            isinstance(slug, str)
            and isinstance(name, str)
            and isinstance(postcode, str)
            and isinstance(state, str)
            and isinstance(commute_mins, int)
        ):
            continue

        raw_rent = item.get("median_weekly_rent")
        raw_crime = item.get("crime_rate_per_100k")
        raw_prop = item.get("property_type")

        score_block = item.get("score")
        overall_score: float | None = None
        if isinstance(score_block, dict) and isinstance(score_block.get("overall"), int | float):
            overall_score = float(score_block["overall"])
        elif slug in grounded:
            previous = grounded[slug]
            overall_score = previous.overall_score
            # A score only applies to the property type it was computed for, and a
            # payload without rent (commute_time) must not erase an earlier figure.
            if raw_prop is None or (
                overall_score is not None and raw_prop != previous.property_type
            ):
                raw_prop = previous.property_type
                raw_rent = previous.median_weekly_rent

        grounded[slug] = SuburbRecommendation(
            slug=slug,
            name=name,
            postcode=postcode,
            state=state,
            property_type=str(raw_prop) if raw_prop is not None else None,
            median_weekly_rent=int(raw_rent) if isinstance(raw_rent, int) else None,
            crime_rate_per_100k=float(raw_crime) if isinstance(raw_crime, int | float) else None,
            cbd_commute_mins=commute_mins,
            overall_score=overall_score,
        )


def _select_recommendations(
    answer: str,
    grounded: dict[str, SuburbRecommendation],
) -> tuple[SuburbRecommendation, ...]:
    """Select grounded suburbs mentioned in the final answer, falling back to top grounded items."""
    if not grounded:
        return ()

    lower_answer = answer.lower()
    mentioned: list[tuple[int, SuburbRecommendation]] = []
    consumed: list[tuple[int, int]] = []
    # Longest names first, so "Carlton North" is not also counted as "Carlton".
    for rec in sorted(grounded.values(), key=lambda r: len(r.name), reverse=True):
        if rec.slug == "melbourne":
            # Require the postcode (e.g. "Melbourne (3000)") so city-level mentions like
            # "Melbourne suburbs" or "suburbs in Melbourne" do not falsely match suburb 3000.
            postcode = re.escape(rec.postcode.lower())
            pattern = (
                rf"(?<![\w-])melbourne(?![\w-])"
                rf"(?:\s*\(\s*|\s*,\s*(?:vic\s*)?|\s+){postcode}(?!\d)"
            )
        else:
            names = f"{re.escape(rec.name.lower())}|{re.escape(rec.slug.lower())}"
            pattern = rf"(?<![\w-])(?:{names})(?![\w-])"
        spans = [
            match.span()
            for match in re.finditer(pattern, lower_answer)
            if not any(match.start() < end and start < match.end() for start, end in consumed)
        ]
        if spans:
            consumed.extend(spans)
            mentioned.append((spans[0][0], rec))

    if mentioned:
        mentioned.sort(key=lambda pair: pair[0])
        return tuple(rec for _, rec in mentioned[:_MAX_RECOMMENDATIONS])

    ordered = sorted(
        grounded.values(),
        key=lambda rec: (rec.overall_score is not None, rec.overall_score or 0.0),
        reverse=True,
    )
    return tuple(ordered[:_MAX_RECOMMENDATIONS])


def _fallback_answer(grounded: dict[str, SuburbRecommendation]) -> str:
    if not grounded:
        return (
            "I reached the processing limit before gathering enough suburb data. "
            "Please try a narrower query (for example, specify budget and commute limit)."
        )
    top = _select_recommendations("", grounded)[:3]
    lines = ["Here are the top matching suburbs retrieved from the database:"]
    for rec in top:
        rent_str = f"${rec.median_weekly_rent}/wk" if rec.median_weekly_rent else "N/A"
        score_str = f", score {rec.overall_score}/100" if rec.overall_score is not None else ""
        lines.append(
            f"- {rec.name} ({rec.postcode}): median rent {rent_str}, "
            f"CBD commute ~{rec.cbd_commute_mins} min{score_str}."
        )
    return "\n".join(lines)


def _timed_out_step(step: int, waited_secs: float) -> AgentStepTrace:
    return AgentStepTrace(
        step=step,
        tool_calls=(),
        input_tokens=0,
        output_tokens=0,
        latency_ms=round(waited_secs * 1000.0, 2),
    )


class AgentOrchestrator:
    """Runs the bounded multi-step tool-calling loop for suburb recommendations."""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        *,
        max_steps: int = 5,
        time_budget_secs: float = 22.0,
        tool_timeout_secs: float = 5.0,
        max_tokens: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._llm = llm_client
        self._tools = tool_registry
        self._max_steps = max_steps
        self._time_budget_secs = time_budget_secs
        self._tool_timeout_secs = tool_timeout_secs
        self._max_tokens = max_tokens
        self._clock = clock

    def _execute_tool_batch(
        self,
        calls: tuple[ToolCall, ...],
        remaining_budget: float,
    ) -> tuple[list[ToolResult], list[ToolCallTrace]]:
        """Execute one or more tool calls in parallel while preserving original call order."""
        per_call_timeout = max(0.1, min(self._tool_timeout_secs, remaining_budget))

        def _run_one(call: ToolCall) -> tuple[ToolResult, float]:
            start = self._clock()
            result = self._tools.execute(call)
            elapsed_ms = round((self._clock() - start) * 1000.0, 2)
            return result, elapsed_ms

        results: list[ToolResult] = []
        traces: list[ToolCallTrace] = []
        max_workers = min(len(calls), 4)
        pool = ThreadPoolExecutor(max_workers=max_workers)
        try:
            submitted = [(call, pool.submit(_run_one, call)) for call in calls]
            deadline = self._clock() + per_call_timeout
            for call, future in submitted:
                wait_secs = max(0.01, deadline - self._clock())
                try:
                    result, elapsed_ms = future.result(timeout=wait_secs)
                except FuturesTimeoutError:
                    elapsed_ms = round(per_call_timeout * 1000.0, 2)
                    result = ToolResult(
                        tool_use_id=call.tool_use_id,
                        name=call.name,
                        content={"error": f"Tool '{call.name}' timed out."},
                        is_error=True,
                    )
                results.append(result)
                traces.append(
                    ToolCallTrace(
                        tool_name=call.name,
                        arguments=call.arguments,
                        status="error" if result.is_error else "ok",
                        duration_ms=elapsed_ms,
                    )
                )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return results, traces

    def _converse_within(
        self,
        timeout_secs: float,
        *,
        messages: list[LLMMessage],
        system_prompt: str,
        tools: list[ToolSpec],
    ) -> LLMResponse | None:
        """Call the LLM, returning None if it does not answer within timeout_secs."""
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(
                self._llm.converse,
                messages=messages,
                system_prompt=system_prompt,
                tools=tools,
                max_tokens=self._max_tokens,
            )
            return future.result(timeout=max(0.0, timeout_secs))
        except FuturesTimeoutError:
            return None
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def run(
        self,
        *,
        message: str,
        profile: ScoringProfile = ScoringProfile.BALANCED,
        property_type: PropertyType = PropertyType.ONE_BR_FLAT,
    ) -> AgentRunResult:
        """Execute the multi-step agent loop and return a grounded recommendation response."""
        run_start = self._clock()
        system_prompt = _build_system_prompt(profile, property_type)
        tool_specs = self._tools.specs()
        messages: list[LLMMessage] = [LLMMessage(role="user", text=message)]

        trace: list[AgentStepTrace] = []
        grounded: dict[str, SuburbRecommendation] = {}
        total_in = 0
        total_out = 0
        model_id = ""
        final_answer = ""
        stopped_reason = "end_turn"
        all_pricing_known = True

        for step in range(1, self._max_steps + 1):
            call_start = self._clock()
            response = self._converse_within(
                self._time_budget_secs - (call_start - run_start),
                messages=messages,
                system_prompt=system_prompt,
                tools=tool_specs,
            )
            if response is None:
                trace.append(_timed_out_step(step, self._clock() - call_start))
                stopped_reason = "time_budget_exceeded"
                final_answer = _fallback_answer(grounded)
                break
            model_id = response.model_id
            total_in += response.usage.input_tokens
            total_out += response.usage.output_tokens
            step_cost = estimate_llm_cost(
                response.model_id,
                response.usage.input_tokens,
                response.usage.output_tokens,
            )
            if not step_cost.pricing_known:
                all_pricing_known = False

            if not response.tool_calls:
                trace.append(
                    AgentStepTrace(
                        step=step,
                        tool_calls=(),
                        input_tokens=response.usage.input_tokens,
                        output_tokens=response.usage.output_tokens,
                        latency_ms=response.latency_ms,
                        estimated_cost_usd=step_cost.cost_usd,
                    )
                )
                final_answer = response.text
                stopped_reason = response.stop_reason or "end_turn"
                break

            remaining = self._time_budget_secs - (self._clock() - run_start)
            if remaining <= 0.0:
                trace.append(
                    AgentStepTrace(
                        step=step,
                        tool_calls=(),
                        input_tokens=response.usage.input_tokens,
                        output_tokens=response.usage.output_tokens,
                        latency_ms=response.latency_ms,
                        estimated_cost_usd=step_cost.cost_usd,
                    )
                )
                stopped_reason = "time_budget_exceeded"
                final_answer = response.text or _fallback_answer(grounded)
                break

            tool_results, tool_traces = self._execute_tool_batch(response.tool_calls, remaining)
            for result in tool_results:
                if not result.is_error:
                    _extract_suburbs_from_payload(result.content, grounded)

            trace.append(
                AgentStepTrace(
                    step=step,
                    tool_calls=tuple(tool_traces),
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    latency_ms=response.latency_ms,
                    estimated_cost_usd=step_cost.cost_usd,
                )
            )

            messages.append(
                LLMMessage(
                    role="assistant",
                    text=response.text or None,
                    tool_calls=response.tool_calls,
                )
            )
            messages.append(
                LLMMessage(
                    role="user",
                    tool_results=tuple(tool_results),
                )
            )

            remaining_after_tools = self._time_budget_secs - (self._clock() - run_start)
            hit_step_limit = step == self._max_steps
            hit_time_limit = remaining_after_tools <= _MIN_SYNTHESIS_BUDGET_SECS

            if hit_step_limit or hit_time_limit:
                stopped_reason = "max_steps_reached" if hit_step_limit else "time_budget_exceeded"
                final_answer = _fallback_answer(grounded)
                if remaining_after_tools >= _MIN_SYNTHESIS_BUDGET_SECS:
                    call_start = self._clock()
                    try:
                        # Bedrock requires toolConfig once the history holds tool blocks;
                        # any tool calls returned by this turn are ignored.
                        synthesis = self._converse_within(
                            self._time_budget_secs - (call_start - run_start),
                            messages=messages,
                            system_prompt=system_prompt,
                            tools=tool_specs,
                        )
                    except ServiceUnavailableError:
                        break
                    if synthesis is None:
                        trace.append(_timed_out_step(step + 1, self._clock() - call_start))
                        stopped_reason = "time_budget_exceeded"
                        break
                    model_id = synthesis.model_id
                    total_in += synthesis.usage.input_tokens
                    total_out += synthesis.usage.output_tokens
                    synth_cost = estimate_llm_cost(
                        synthesis.model_id,
                        synthesis.usage.input_tokens,
                        synthesis.usage.output_tokens,
                    )
                    if not synth_cost.pricing_known:
                        all_pricing_known = False
                    trace.append(
                        AgentStepTrace(
                            step=step + 1,
                            tool_calls=(),
                            input_tokens=synthesis.usage.input_tokens,
                            output_tokens=synthesis.usage.output_tokens,
                            latency_ms=synthesis.latency_ms,
                            estimated_cost_usd=synth_cost.cost_usd,
                        )
                    )
                    final_answer = synthesis.text or final_answer
                break

        total_latency_ms = round((self._clock() - run_start) * 1000.0, 2)
        total_cost_usd = round(sum(step_trace.estimated_cost_usd for step_trace in trace), 8)
        recommendations = _select_recommendations(final_answer, grounded)

        return AgentRunResult(
            answer=final_answer,
            recommendations=recommendations,
            trace=tuple(trace),
            model_id=model_id,
            steps=len(trace),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_latency_ms=total_latency_ms,
            stopped_reason=stopped_reason,
            estimated_cost_usd=total_cost_usd,
            pricing_known=all_pricing_known,
        )
