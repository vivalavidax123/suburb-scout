"""Framework-free domain contracts for LLM invocation, tool calls, and commute estimates."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """JSON-schema description of a callable agent tool."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Single tool invocation requested by an LLM."""

    tool_use_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured outcome returned to the LLM for a specific tool_use_id."""

    tool_use_id: str
    name: str
    content: dict[str, Any]
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """Provider-agnostic conversation message supporting text, toolUse, and toolResult."""

    role: Literal["user", "assistant"]
    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token consumption reported by a single LLM invocation."""

    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by an LLMClient adapter."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str
    usage: TokenUsage
    model_id: str
    latency_ms: float


@dataclass(frozen=True, slots=True)
class SuburbSearchRow:
    """Suburb master attributes joined with latest rent and crime metrics."""

    slug: str
    name: str
    postcode: str
    state: str
    lga: str
    region: str
    latitude: float
    longitude: float
    population: int
    cbd_distance_km: float
    cbd_commute_mins: int
    transit_modes: tuple[str, ...]
    description: str
    property_type: str | None
    median_weekly_rent: int | None
    rent_period: str | None
    crime_rate_per_100k: float | None
    crime_year: int | None
    rent_basis: str | None = None


@dataclass(frozen=True, slots=True)
class CommuteEstimate:
    """Public-transport commute summary from a suburb to Melbourne CBD."""

    suburb_name: str
    cbd_commute_mins: int
    transit_modes: tuple[str, ...]
    source: str
    note: str


class LLMClient(Protocol):
    """Port interface for multi-turn tool-capable LLM inference."""

    def converse(
        self,
        *,
        messages: Sequence[LLMMessage],
        system_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Invoke the LLM and return normalized text, tool calls, and token usage."""
        ...


class CommuteProvider(Protocol):
    """Port interface for retrieving CBD public-transport commute estimates."""

    def get_cbd_commute(self, suburb: SuburbSearchRow) -> CommuteEstimate:
        """Return a CBD public-transport commute estimate for the given suburb."""
        ...
