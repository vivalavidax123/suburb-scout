"""Protected POST /v1/chat endpoint driving the Melbourne suburb recommendation agent."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import AgentOrchestratorDep, AuthenticatedClient
from app.domain.errors import ServiceUnavailableError
from app.domain.models import PropertyType, ScoringProfile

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


class ChatResponse(BaseModel):
    """Response payload for POST /v1/chat."""

    answer: str
    recommendations: list[SuburbRecommendationResponse]
    trace: list[AgentStepTraceResponse]
    usage: ChatUsageResponse


@router.post("/chat", response_model=ChatResponse)
def chat_recommend(
    payload: ChatRequest,
    _client: AuthenticatedClient,
    orchestrator: AgentOrchestratorDep,
) -> ChatResponse:
    """Run the multi-step suburb recommendation agent and return grounded results."""
    try:
        result = orchestrator.run(
            message=payload.message,
            profile=payload.profile,
            property_type=payload.property_type,
        )
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("Suburb database is temporarily unavailable.") from exc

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
        ),
    )
