"""Protected POST /v1/chat endpoint driving the Melbourne suburb recommendation agent."""

import time
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import AgentOrchestratorDep, AuthenticatedClient, MetricsEmitterDep
from app.domain.errors import ServiceUnavailableError
from app.domain.models import PropertyType, ScoringProfile
from app.domain.observability import MetricDatum, MetricUnit

router = APIRouter(prefix="/v1", tags=["chat"])


class ChatRequest(BaseModel):
    """Natural-language suburb recommendation query."""

    message: str = Field(
        min_length=1,
        max_length=2000,
        description="User housing preferences in natural language.",
    )
    profile: ScoringProfile = Field(
        default=ScoringProfile.BALANCED,
        description="Default scoring profile preference.",
    )
    property_type: PropertyType = Field(
        default=PropertyType.ONE_BR_FLAT,
        description="Default property type for rent lookups.",
    )

    @field_validator("message")
    @classmethod
    def _reject_blank_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank.")
        return stripped


class ToolCallTraceResponse(BaseModel):
    """Telemetry for a single tool invocation."""

    tool_name: str
    arguments: dict[str, Any]
    status: str
    duration_ms: float


class AgentStepTraceResponse(BaseModel):
    """Telemetry for one agent reasoning step."""

    step: int
    tool_calls: list[ToolCallTraceResponse]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class SuburbRecommendationResponse(BaseModel):
    """Grounded suburb recommendation card returned alongside the natural-language answer."""

    slug: str
    name: str
    postcode: str
    state: str
    property_type: str | None
    median_weekly_rent: int | None
    crime_rate_per_100k: float | None
    cbd_commute_mins: int
    overall_score: float | None


class ChatUsageResponse(BaseModel):
    """Aggregate token and latency usage for a chat request."""

    model_id: str
    steps: int
    total_input_tokens: int
    total_output_tokens: int
    total_latency_ms: float
    stopped_reason: str
    estimated_cost_usd: float


class ChatResponse(BaseModel):
    """Response payload for POST /v1/chat."""

    answer: str
    recommendations: list[SuburbRecommendationResponse]
    trace: list[AgentStepTraceResponse]
    usage: ChatUsageResponse


@router.post("/chat", response_model=ChatResponse)
def chat_recommend(
    request: Request,
    payload: ChatRequest,
    _client: AuthenticatedClient,
    orchestrator: AgentOrchestratorDep,
    metrics_emitter: MetricsEmitterDep,
) -> ChatResponse:
    """Run the multi-step suburb recommendation agent and return grounded results."""
    request_id: str | None = getattr(request.state, "request_id", None)
    start = time.perf_counter()
    try:
        result = orchestrator.run(
            message=payload.message,
            profile=payload.profile,
            property_type=payload.property_type,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        metrics_emitter.emit(
            operation="chat_agent",
            metrics=(
                MetricDatum("ChatRequestCount", 1, MetricUnit.COUNT),
                MetricDatum("ChatErrorCount", 1, MetricUnit.COUNT),
                MetricDatum("ChatLatencyMs", elapsed_ms, MetricUnit.MILLISECONDS),
            ),
            properties={
                "request_id": request_id,
                "error_type": type(exc).__name__,
            },
        )
        if isinstance(exc, SQLAlchemyError):
            raise ServiceUnavailableError("Suburb database is temporarily unavailable.") from exc
        raise

    tool_call_count = sum(len(step.tool_calls) for step in result.trace)
    tool_error_count = sum(
        1 for step in result.trace for tc in step.tool_calls if tc.status != "ok"
    )
    metrics_emitter.emit(
        operation="chat_agent",
        metrics=(
            MetricDatum("ChatRequestCount", 1, MetricUnit.COUNT),
            MetricDatum("ChatErrorCount", 0, MetricUnit.COUNT),
            MetricDatum("ChatLatencyMs", result.total_latency_ms, MetricUnit.MILLISECONDS),
            MetricDatum("AgentSteps", result.steps, MetricUnit.COUNT),
            MetricDatum("LlmInputTokens", result.total_input_tokens, MetricUnit.COUNT),
            MetricDatum("LlmOutputTokens", result.total_output_tokens, MetricUnit.COUNT),
            MetricDatum("EstimatedCostUsd", result.estimated_cost_usd, MetricUnit.NONE),
            MetricDatum("ToolCallCount", tool_call_count, MetricUnit.COUNT),
            MetricDatum("ToolErrorCount", tool_error_count, MetricUnit.COUNT),
        ),
        properties={
            "request_id": request_id,
            "model_id": result.model_id,
            "stopped_reason": result.stopped_reason,
            "recommendation_count": len(result.recommendations),
            "pricing_known": result.pricing_known,
        },
    )

    return ChatResponse(
        answer=result.answer,
        recommendations=[
            SuburbRecommendationResponse(
                slug=rec.slug,
                name=rec.name,
                postcode=rec.postcode,
                state=rec.state,
                property_type=rec.property_type,
                median_weekly_rent=rec.median_weekly_rent,
                crime_rate_per_100k=rec.crime_rate_per_100k,
                cbd_commute_mins=rec.cbd_commute_mins,
                overall_score=rec.overall_score,
            )
            for rec in result.recommendations
        ],
        trace=[
            AgentStepTraceResponse(
                step=step.step,
                tool_calls=[
                    ToolCallTraceResponse(
                        tool_name=tc.tool_name,
                        arguments=tc.arguments,
                        status=tc.status,
                        duration_ms=tc.duration_ms,
                    )
                    for tc in step.tool_calls
                ],
                input_tokens=step.input_tokens,
                output_tokens=step.output_tokens,
                latency_ms=step.latency_ms,
                estimated_cost_usd=step.estimated_cost_usd,
            )
            for step in result.trace
        ],
        usage=ChatUsageResponse(
            model_id=result.model_id,
            steps=result.steps,
            total_input_tokens=result.total_input_tokens,
            total_output_tokens=result.total_output_tokens,
            total_latency_ms=result.total_latency_ms,
            stopped_reason=result.stopped_reason,
            estimated_cost_usd=result.estimated_cost_usd,
        ),
    )
