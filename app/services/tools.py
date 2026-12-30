"""Pydantic-validated tool registry and grounded Melbourne suburb agent tools."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.domain.agent import CommuteProvider, SuburbSearchRow, ToolCall, ToolResult, ToolSpec
from app.domain.errors import ServiceUnavailableError
from app.domain.models import PropertyType, ScoringProfile, SuburbMetricsInput
from app.domain.rag import EmbeddingClient
from app.domain.scoring import DEFAULT_MAX_COMMUTE_MINS, score_suburb
from app.repositories.rag_repo import SuburbDocumentRepository
from app.repositories.suburb_repo import SuburbRepository


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Registered tool metadata, Pydantic input model, and execution handler."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], dict[str, Any]]


class ToolRegistry:
    """Stores callable agent tools, exports JSON schemas, and validates untrusted LLM inputs."""

    def __init__(self, tools: list[ToolDefinition] | None = None) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition by unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {tool.name!r}")
        self._tools[tool.name] = tool

    def specs(self) -> list[ToolSpec]:
        """Export Bedrock-compatible JSON Schema specs for all registered tools."""
        return [
            ToolSpec(
                name=tool.name,
                description=tool.description,
                input_schema=tool.args_model.model_json_schema(),
            )
            for tool in self._tools.values()
        ]

    def execute(self, call: ToolCall) -> ToolResult:
        """Validate tool arguments with Pydantic and execute the registered handler."""
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                tool_use_id=call.tool_use_id,
                name=call.name,
                content={"error": f"Unknown tool: {call.name!r}"},
                is_error=True,
            )

        try:
            validated_args = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            error_summary = "; ".join(
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
            )
            return ToolResult(
                tool_use_id=call.tool_use_id,
                name=call.name,
                content={"error": f"Invalid arguments for {call.name}: {error_summary}"},
                is_error=True,
            )

        try:
            result_payload = tool.handler(validated_args)
        except ValueError as exc:
            return ToolResult(
                tool_use_id=call.tool_use_id,
                name=call.name,
                content={"error": str(exc)},
                is_error=True,
            )

        return ToolResult(
            tool_use_id=call.tool_use_id,
            name=call.name,
            content=result_payload,
            is_error="error" in result_payload,
        )


# --- Tool input schemas ---


class SearchSuburbsArgs(BaseModel):
    """Input parameters for parameterized suburb search."""

    property_type: PropertyType = Field(
        default=PropertyType.ONE_BR_FLAT,
        description="Property type for weekly median rent filtering (e.g. 1br_flat, 2br_flat).",
    )
    max_weekly_rent: int | None = Field(
        default=None,
        ge=100,
        le=5000,
        description="Maximum median weekly rent in AUD.",
    )
    max_commute_mins: int | None = Field(
        default=None,
        ge=1,
        le=180,
        description="Maximum typical weekday peak public-transport commute to Melbourne CBD.",
    )
    max_crime_rate_per_100k: float | None = Field(
        default=None,
        ge=0.0,
        description="Maximum annual recorded crime rate per 100,000 residents.",
    )
    region: str | None = Field(
        default=None,
        max_length=50,
        description="Optional Melbourne region filter (e.g. Inner North, Inner East, West).",
    )
    require_rail_or_tram: bool = Field(
        default=False,
        description="If true, only include suburbs with train or tram access.",
    )
    limit: int = Field(default=8, ge=1, le=15, description="Maximum number of suburbs to return.")


class SuburbLookupArgs(BaseModel):
    """Input parameters for looking up a single Melbourne suburb."""

    suburb: str = Field(
        min_length=1,
        max_length=100,
        description="Melbourne suburb name or slug (e.g. 'Carlton North' or 'carlton-north').",
    )


class SuburbProfileArgs(SuburbLookupArgs):
    """Input parameters for retrieving a suburb profile."""

    property_type: PropertyType = Field(
        default=PropertyType.ONE_BR_FLAT,
        description="Property type used to select the headline weekly median rent.",
    )


class ScoreSuburbArgs(BaseModel):
    """Input parameters for scoring a single suburb."""

    suburb: str = Field(min_length=1, max_length=100, description="Suburb name or slug.")
    property_type: PropertyType = Field(
        default=PropertyType.ONE_BR_FLAT,
        description="Property type used to select the weekly median rent.",
    )
    profile: ScoringProfile = Field(
        default=ScoringProfile.BALANCED,
        description="Weighting preset: balanced, student, family, or commuter.",
    )
    target_weekly_rent: int | None = Field(
        default=None,
        ge=100,
        le=5000,
        description="Optional user weekly rent budget in AUD.",
    )
    max_commute_mins: int = Field(
        default=DEFAULT_MAX_COMMUTE_MINS,
        ge=5,
        le=180,
        description="Target maximum CBD public-transport commute in minutes.",
    )


class CompareSuburbsArgs(BaseModel):
    """Input parameters for comparing 2 to 5 suburbs side-by-side."""

    suburbs: list[str] = Field(
        min_length=2,
        max_length=5,
        description="List of 2 to 5 Melbourne suburb names or slugs to compare.",
    )
    property_type: PropertyType = Field(default=PropertyType.ONE_BR_FLAT)
    profile: ScoringProfile = Field(default=ScoringProfile.BALANCED)
    target_weekly_rent: int | None = Field(default=None, ge=100, le=5000)
    max_commute_mins: int = Field(default=DEFAULT_MAX_COMMUTE_MINS, ge=5, le=180)


class SearchSuburbGuidesArgs(BaseModel):
    """Input parameters for hybrid RAG retrieval over Melbourne suburb guides."""

    query: str = Field(
        min_length=2,
        max_length=300,
        description="Qualitative lifestyle/neighbourhood query (e.g. 'quiet leafy parks cafes').",
    )
    property_type: PropertyType = Field(
        default=PropertyType.ONE_BR_FLAT,
        description="Property type used to join current weekly median rent.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of matching suburb guides to return.",
    )


def _search_row_to_dict(row: SuburbSearchRow) -> dict[str, Any]:
    return {
        "slug": row.slug,
        "name": row.name,
        "postcode": row.postcode,
        "state": row.state,
        "lga": row.lga,
        "region": row.region,
        "population": row.population,
        "cbd_distance_km": row.cbd_distance_km,
        "cbd_commute_mins": row.cbd_commute_mins,
        "transit_modes": list(row.transit_modes),
        "property_type": row.property_type,
        "median_weekly_rent": row.median_weekly_rent,
        "rent_period": row.rent_period,
        "rent_basis": row.rent_basis,
        "crime_rate_per_100k": row.crime_rate_per_100k,
        "crime_year": row.crime_year,
        "description": row.description,
    }


def _score_row(
    row: SuburbSearchRow,
    *,
    profile: ScoringProfile,
    target_weekly_rent: int | None,
    max_commute_mins: int,
) -> dict[str, Any]:
    if row.median_weekly_rent is None or row.crime_rate_per_100k is None:
        return {
            "error": (
                f"Suburb '{row.name}' is missing rent ({row.property_type}) or crime metrics "
                "required for scoring."
            )
        }
    score = score_suburb(
        SuburbMetricsInput(
            suburb_name=row.name,
            median_weekly_rent=row.median_weekly_rent,
            crime_rate_per_100k=row.crime_rate_per_100k,
            cbd_commute_mins=row.cbd_commute_mins,
            transit_modes=row.transit_modes,
        ),
        profile=profile,
        target_weekly_rent=target_weekly_rent,
        max_commute_mins=max_commute_mins,
    )
    payload = _search_row_to_dict(row)
    payload["score"] = {
        "overall": score.overall,
        "affordability": score.affordability,
        "safety": score.safety,
        "commute": score.commute,
        "profile": score.profile,
        "notes": list(score.notes),
    }
    return payload


def build_suburb_tools(
    session_factory: sessionmaker[Session],
    commute_provider: CommuteProvider,
    embedding_client: EmbeddingClient | None = None,
) -> ToolRegistry:
    """Construct grounded Melbourne suburb tools with thread-safe per-call DB sessions."""

    def _handle_search_suburbs(args: SearchSuburbsArgs) -> dict[str, Any]:
        with session_factory() as session:
            rows = SuburbRepository(session).search_suburbs(
                property_type=args.property_type,
                max_weekly_rent=args.max_weekly_rent,
                max_commute_mins=args.max_commute_mins,
                max_crime_rate_per_100k=args.max_crime_rate_per_100k,
                region=args.region,
                require_rail_or_tram=args.require_rail_or_tram,
                limit=args.limit,
            )
        return {
            "count": len(rows),
            "suburbs": [_search_row_to_dict(row) for row in rows],
        }

    def _handle_get_suburb_profile(args: SuburbProfileArgs) -> dict[str, Any]:
        with session_factory() as session:
            repo = SuburbRepository(session)
            row = repo.find_suburb_with_latest_metrics(
                args.suburb, property_type=args.property_type
            )
            if row is None:
                return {"error": f"Suburb not found: {args.suburb!r}"}
            orm_row = repo.get_by_slug_with_metrics(row.slug)
            if orm_row is None:
                return {"error": f"Suburb not found: {args.suburb!r}"}
            rents = [
                {
                    "property_type": m.property_type,
                    "period": m.period,
                    "median_weekly_rent": m.median_weekly_rent,
                    "annual_change_pct": m.annual_change_pct,
                }
                for m in sorted(orm_row.rental_metrics, key=lambda r: (r.period, r.property_type))
            ]
            crimes = [
                {
                    "year": c.year,
                    "total_incidents": c.total_incidents,
                    "rate_per_100k": c.rate_per_100k,
                    "violent_rate_per_100k": c.violent_rate_per_100k,
                    "property_rate_per_100k": c.property_rate_per_100k,
                }
                for c in sorted(orm_row.crime_metrics, key=lambda c: c.year, reverse=True)
            ]
        profile = _search_row_to_dict(row)
        profile["all_rental_metrics"] = rents
        profile["all_crime_metrics"] = crimes
        return {"suburb": profile}

    def _handle_score_suburb(args: ScoreSuburbArgs) -> dict[str, Any]:
        with session_factory() as session:
            row = SuburbRepository(session).find_suburb_with_latest_metrics(
                args.suburb, property_type=args.property_type
            )
        if row is None:
            return {"error": f"Suburb not found: {args.suburb!r}"}
        scored = _score_row(
            row,
            profile=args.profile,
            target_weekly_rent=args.target_weekly_rent,
            max_commute_mins=args.max_commute_mins,
        )
        if "error" in scored:
            return scored
        return {"suburb": scored}

    def _handle_compare_suburbs(args: CompareSuburbsArgs) -> dict[str, Any]:
        compared: list[dict[str, Any]] = []
        missing: list[str] = []
        missing_metrics: list[str] = []
        with session_factory() as session:
            repo = SuburbRepository(session)
            for name in args.suburbs:
                row = repo.find_suburb_with_latest_metrics(name, property_type=args.property_type)
                if row is None:
                    missing.append(name)
                    continue
                scored = _score_row(
                    row,
                    profile=args.profile,
                    target_weekly_rent=args.target_weekly_rent,
                    max_commute_mins=args.max_commute_mins,
                )
                if "error" in scored:
                    missing_metrics.append(row.name)
                else:
                    compared.append(scored)

        if not compared:
            return {
                "error": (
                    f"No requested suburb could be compared. Suburbs not found: {missing}. "
                    f"Suburbs missing rent or crime metrics: {missing_metrics}."
                ),
                "not_found": missing,
                "missing_metrics": missing_metrics,
            }

        compared.sort(key=lambda item: float(item["score"]["overall"]), reverse=True)
        return {
            "suburbs": compared,
            "not_found": missing,
            "missing_metrics": missing_metrics,
        }

    def _handle_commute_time(args: SuburbLookupArgs) -> dict[str, Any]:
        with session_factory() as session:
            row = SuburbRepository(session).find_suburb_with_latest_metrics(args.suburb)
        if row is None:
            return {"error": f"Suburb not found: {args.suburb!r}"}
        estimate = commute_provider.get_cbd_commute(row)
        # No rent fields here: this tool takes no property type, so any rent would be a guess.
        suburb = _search_row_to_dict(row)
        for key in ("property_type", "median_weekly_rent", "rent_period", "rent_basis"):
            del suburb[key]
        return {
            "suburb": suburb,
            "commute": {
                "suburb_name": estimate.suburb_name,
                "cbd_commute_mins": estimate.cbd_commute_mins,
                "transit_modes": list(estimate.transit_modes),
                "source": estimate.source,
                "note": estimate.note,
            },
        }

    tools = [
        ToolDefinition(
            name="search_suburbs",
            description=(
                "Filter Melbourne suburbs using parameterized SQL by weekly median rent, "
                "property type, CBD commute minutes, crime rate per 100k, region, "
                "and rail/tram access."
            ),
            args_model=SearchSuburbsArgs,
            handler=_handle_search_suburbs,
        ),
        ToolDefinition(
            name="get_suburb_profile",
            description=(
                "Retrieve the full profile, description, all rental medians, and crime "
                "statistics for a single Melbourne suburb by name or slug."
            ),
            args_model=SuburbProfileArgs,
            handler=_handle_get_suburb_profile,
        ),
        ToolDefinition(
            name="score_suburb",
            description=(
                "Compute a 0-100 multi-pillar suitability score (affordability, safety, "
                "commute) for a single Melbourne suburb under a chosen weighting profile."
            ),
            args_model=ScoreSuburbArgs,
            handler=_handle_score_suburb,
        ),
        ToolDefinition(
            name="compare_suburbs",
            description=(
                "Compare 2 to 5 Melbourne suburbs side-by-side with rents, crime rates, "
                "CBD commutes, and suitability scores ranked highest first."
            ),
            args_model=CompareSuburbsArgs,
            handler=_handle_compare_suburbs,
        ),
        ToolDefinition(
            name="commute_time",
            description=(
                "Look up weekday peak public-transport commute time and transit modes from "
                "a Melbourne suburb to Melbourne CBD."
            ),
            args_model=SuburbLookupArgs,
            handler=_handle_commute_time,
        ),
    ]

    if embedding_client is not None:
        active_embedding_client = embedding_client

        def _handle_search_suburb_guides(args: SearchSuburbGuidesArgs) -> dict[str, Any]:
            # Compute query embedding BEFORE opening a DB connection (pool size is 2+2).
            query_vector: tuple[float, ...] | None = None
            mode = "hybrid"
            try:
                query_vector = active_embedding_client.embed(args.query)
            except ServiceUnavailableError:
                mode = "full_text_fallback"

            with session_factory() as session:
                rag_repo = SuburbDocumentRepository(session)
                if rag_repo.count_for_model(active_embedding_client.model_id) == 0:
                    return {
                        "error": (
                            "No suburb guides are indexed for embedding model "
                            f"{active_embedding_client.model_id!r}. Run 'uv run poe index-guides'."
                        )
                    }
                docs = rag_repo.hybrid_search(
                    query=args.query,
                    query_vector=query_vector,
                    embedding_model=active_embedding_client.model_id,
                    property_type=args.property_type,
                    limit=args.limit,
                )

            return {
                "count": len(docs),
                "mode": mode,
                "suburbs": [
                    {
                        **_search_row_to_dict(doc.suburb),
                        "guide_title": doc.title,
                        "guide_excerpt": doc.content,
                        "rrf_score": round(doc.rrf_score, 4),
                    }
                    for doc in docs
                ],
            }

        tools.append(
            ToolDefinition(
                name="search_suburb_guides",
                description=(
                    "Hybrid semantic + full-text search over Melbourne suburb lifestyle guides "
                    "for qualitative preferences (e.g. quiet streets, cafes, parks, university "
                    "precinct, bayside), joined with current rent and crime metrics."
                ),
                args_model=SearchSuburbGuidesArgs,
                handler=_handle_search_suburb_guides,
            )
        )

    return ToolRegistry(tools)
