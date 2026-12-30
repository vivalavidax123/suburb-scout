"""Unit tests for AgentOrchestrator loop and BedrockConverseClient adapter."""

import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from pydantic import BaseModel

from app.domain.agent import LLMMessage, LLMResponse, TokenUsage, ToolCall, ToolResult, ToolSpec
from app.domain.errors import ServiceUnavailableError
from app.domain.models import PropertyType, ScoringProfile
from app.repositories.llm_bedrock import BedrockConverseClient, FakeLLMClient
from app.services.agent import AgentOrchestrator
from app.services.tools import ToolDefinition, ToolRegistry


class _EmptyArgs(BaseModel):
    pass


class _SuburbArgs(BaseModel):
    suburb: str


def _suburb_payload(slug: str, name: str, rent: int, score: float | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "slug": slug,
        "name": name,
        "postcode": "3054",
        "state": "VIC",
        "property_type": "1br_flat",
        "median_weekly_rent": rent,
        "crime_rate_per_100k": 4452.0,
        "cbd_commute_mins": 18,
    }
    if score is not None:
        data["score"] = {"overall": score}
    return data


def test_agent_multistep_loop_grounds_recommendations_and_tracks_usage() -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="search_suburbs",
                description="Search suburbs",
                args_model=_EmptyArgs,
                handler=lambda _: {
                    "suburbs": [
                        _suburb_payload("carlton-north", "Carlton North", 490),
                        _suburb_payload("parkville", "Parkville", 485),
                    ]
                },
            ),
            ToolDefinition(
                name="score_suburb",
                description="Score a suburb",
                args_model=_SuburbArgs,
                handler=lambda args: {
                    "suburb": _suburb_payload("carlton-north", args.suburb, 490, score=86.4)
                },
            ),
        ]
    )

    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(ToolCall("tc-1", "search_suburbs", {}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=200, output_tokens=30),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=110.0,
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall("tc-2", "score_suburb", {"suburb": "Carlton North"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=320, output_tokens=25),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=120.0,
            ),
            LLMResponse(
                text="I recommend Carlton North (median $490/wk, score 86.4/100) for students.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=400, output_tokens=60),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=140.0,
            ),
        ]
    )

    orchestrator = AgentOrchestrator(llm, registry, max_steps=5)
    result = orchestrator.run(
        message="Best student suburb under $550?",
        profile=ScoringProfile.STUDENT,
        property_type=PropertyType.ONE_BR_FLAT,
    )

    assert result.stopped_reason == "end_turn"
    assert result.steps == 3
    assert result.total_input_tokens == 920
    assert result.total_output_tokens == 115
    assert [rec.slug for rec in result.recommendations] == ["carlton-north"]
    assert result.recommendations[0].overall_score == 86.4
    assert [step.tool_calls[0].tool_name for step in result.trace[:2]] == [
        "search_suburbs",
        "score_suburb",
    ]


def test_agent_executes_parallel_tool_calls_in_order_and_handles_self_correction() -> None:
    def _score_handler(args: _SuburbArgs) -> dict[str, Any]:
        if args.suburb == "TypoSuburb":
            return {"error": "Suburb not found: 'TypoSuburb'"}
        return {"suburb": _suburb_payload("parkville", args.suburb, 485, score=84.0)}

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="score_suburb",
                description="Score a suburb",
                args_model=_SuburbArgs,
                handler=_score_handler,
            )
        ]
    )

    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall("tc-1", "score_suburb", {"suburb": "TypoSuburb"}),
                    ToolCall("tc-2", "score_suburb", {"suburb": "Parkville"}),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(100, 20),
                model_id="fake-model",
                latency_ms=50.0,
            ),
            LLMResponse(
                text="Parkville scores 84.0/100.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(180, 30),
                model_id="fake-model",
                latency_ms=60.0,
            ),
        ]
    )

    result = AgentOrchestrator(llm, registry).run(message="Score Parkville")

    assert result.steps == 2
    assert [tc.status for tc in result.trace[0].tool_calls] == ["error", "ok"]
    # Verify error tool_result was passed back to LLM on step 2 for self-correction.
    second_call_messages = llm.calls[1].messages
    tool_result_msg = second_call_messages[-1]
    assert tool_result_msg.tool_results[0].is_error is True
    assert tool_result_msg.tool_results[1].is_error is False
    assert [rec.slug for rec in result.recommendations] == ["parkville"]


def test_agent_handles_tool_timeout_and_max_steps_synthesis() -> None:
    def _slow_handler(_: _EmptyArgs) -> dict[str, Any]:
        time.sleep(0.5)
        return {"ok": True}

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="slow_tool",
                description="Slow tool",
                args_model=_EmptyArgs,
                handler=_slow_handler,
            )
        ]
    )
    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(ToolCall("tc-1", "slow_tool", {}),),
                stop_reason="tool_use",
                usage=TokenUsage(50, 10),
                model_id="fake-model",
                latency_ms=10.0,
            ),
            LLMResponse(
                text="The lookup timed out; please retry shortly.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(80, 15),
                model_id="fake-model",
                latency_ms=10.0,
            ),
        ]
    )

    orchestrator = AgentOrchestrator(
        llm,
        registry,
        max_steps=1,
        time_budget_secs=10.0,
        tool_timeout_secs=0.1,
    )
    result = orchestrator.run(message="Check slow tool")

    assert result.stopped_reason == "max_steps_reached"
    assert result.trace[0].tool_calls[0].status == "error"
    assert "timed out" in llm.calls[1].messages[-1].tool_results[0].content["error"]
    assert [spec.name for spec in llm.calls[1].tools] == ["slow_tool"]


def test_bedrock_converse_client_formats_payload_and_maps_client_error() -> None:
    mock_boto = MagicMock()
    mock_boto.converse.return_value = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"text": "Checking suburbs."},
                    {
                        "toolUse": {
                            "toolUseId": "tu-1",
                            "name": "search_suburbs",
                            "input": {"max_weekly_rent": 550},
                        }
                    },
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 123, "outputTokens": 45},
    }

    adapter = BedrockConverseClient(model_id="amazon.nova-micro-v1:0", client=mock_boto)
    resp = adapter.converse(
        messages=[
            LLMMessage(role="user", text="Budget $550"),
            LLMMessage(
                role="assistant",
                tool_calls=(ToolCall("tu-0", "search_suburbs", {"limit": 3}),),
            ),
            LLMMessage(
                role="user",
                tool_results=(ToolResult("tu-0", "search_suburbs", {"count": 0}, is_error=False),),
            ),
        ],
        system_prompt="You are Suburb Scout.",
        tools=(ToolSpec("search_suburbs", "Search", {"type": "object"}),),
        max_tokens=512,
        temperature=0.1,
    )

    assert resp.stop_reason == "tool_use"
    assert resp.usage == TokenUsage(123, 45)
    assert resp.tool_calls[0].name == "search_suburbs"

    kwargs = mock_boto.converse.call_args.kwargs
    assert kwargs["modelId"] == "amazon.nova-micro-v1:0"
    assert kwargs["inferenceConfig"] == {"maxTokens": 512, "temperature": 0.1}
    assert "toolConfig" in kwargs
    assert kwargs["messages"][2]["content"][0]["toolResult"]["status"] == "success"

    mock_boto.converse.side_effect = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
        "Converse",
    )
    with pytest.raises(ServiceUnavailableError):
        adapter.converse(
            messages=[LLMMessage(role="user", text="hi")],
            system_prompt="sys",
        )


def _tool_response(*calls: ToolCall) -> LLMResponse:
    return LLMResponse("", calls, "tool_use", TokenUsage(10, 5), "fake-model", 1.0)


def _text_response(text: str) -> LLMResponse:
    return LLMResponse(text, (), "end_turn", TokenUsage(10, 5), "fake-model", 1.0)


def _static_registry(**payloads: dict[str, Any]) -> ToolRegistry:
    def _tool(name: str, payload: dict[str, Any]) -> ToolDefinition:
        return ToolDefinition(name, name, _EmptyArgs, lambda _: payload)

    return ToolRegistry([_tool(name, payload) for name, payload in payloads.items()])


def _strict_bedrock_boto(*, fail_synthesis: bool = False) -> MagicMock:
    """Stub enforcing Converse's rule: tool blocks in history require toolConfig."""

    def _converse(**kwargs: Any) -> dict[str, Any]:
        has_tool_blocks = any(
            "toolUse" in block or "toolResult" in block
            for message in kwargs["messages"]
            for block in message["content"]
        )
        if has_tool_blocks and ("toolConfig" not in kwargs or fail_synthesis):
            raise ClientError({"Error": {"Code": "ValidationException"}}, "Converse")
        tool_use = {"toolUse": {"toolUseId": "tu-1", "name": "search", "input": {}}}
        # The synthesis turn also asks for a tool, which the orchestrator must ignore.
        text = [{"text": "Carlton North is a good pick."}] if has_tool_blocks else []
        return {"output": {"message": {"content": [*text, tool_use]}}}

    boto = MagicMock()
    boto.converse.side_effect = _converse
    return boto


_CARLTON_NORTH_SEARCH = {"suburbs": [_suburb_payload("carlton-north", "Carlton North", 490)]}


def test_synthesis_call_keeps_tool_config_for_bedrock_tool_history() -> None:
    boto = _strict_bedrock_boto()
    llm = BedrockConverseClient(model_id="m", client=boto)
    registry = _static_registry(search=_CARLTON_NORTH_SEARCH)

    result = AgentOrchestrator(llm, registry, max_steps=1).run(message="hi")

    assert result.stopped_reason == "max_steps_reached"
    assert result.answer == "Carlton North is a good pick."
    assert "toolConfig" in boto.converse.call_args.kwargs
    assert boto.converse.call_count == 2


def test_synthesis_service_error_falls_back_to_grounded_answer() -> None:
    llm = BedrockConverseClient(model_id="m", client=_strict_bedrock_boto(fail_synthesis=True))
    registry = _static_registry(search=_CARLTON_NORTH_SEARCH)

    result = AgentOrchestrator(llm, registry, max_steps=1).run(message="hi")

    assert result.stopped_reason == "max_steps_reached"
    assert "Carlton North" in result.answer
    assert [rec.slug for rec in result.recommendations] == ["carlton-north"]


class _StallingLLM(FakeLLMClient):
    """Serves the scripted responses, then stalls on every later call."""

    def converse(self, **kwargs: Any) -> LLMResponse:
        try:
            return super().converse(**kwargs)
        except RuntimeError:
            time.sleep(3.5)
            return _text_response("too late")


@pytest.mark.parametrize(
    ("scripted", "max_steps", "budget"),
    [
        (0, 5, 0.3),  # first call stalls
        (1, 5, 2.3),  # later loop call stalls
        (1, 1, 2.3),  # synthesis call stalls
    ],
)
def test_stalled_llm_call_is_bounded_by_time_budget(
    scripted: int, max_steps: int, budget: float
) -> None:
    llm = _StallingLLM([_tool_response(ToolCall("t1", "search", {}))][:scripted])
    registry = _static_registry(search=_CARLTON_NORTH_SEARCH)
    orchestrator = AgentOrchestrator(llm, registry, max_steps=max_steps, time_budget_secs=budget)

    start = time.monotonic()
    result = orchestrator.run(message="hi")

    assert time.monotonic() - start < budget + 0.5
    assert result.stopped_reason == "time_budget_exceeded"
    assert result.answer and result.answer != "too late"
    assert [rec.slug for rec in result.recommendations] == ["carlton-north"][:scripted]


def test_bedrock_client_limits_total_attempts() -> None:
    adapter = BedrockConverseClient(model_id="m")
    assert adapter._client.meta.config.retries["total_max_attempts"] == 2


def test_other_property_type_does_not_overwrite_scored_rent() -> None:
    scored = _suburb_payload("carlton-north", "Carlton North", 960, score=70.0)
    scored["property_type"] = "3br_house"
    registry = _static_registry(
        score={"suburb": scored},
        profile={"suburb": _suburb_payload("carlton-north", "Carlton North", 490)},
    )
    llm = FakeLLMClient(
        [
            _tool_response(ToolCall("t1", "score", {})),
            _tool_response(ToolCall("t2", "profile", {})),
            _text_response("Carlton North."),
        ]
    )

    (rec,) = AgentOrchestrator(llm, registry).run(message="hi").recommendations

    assert rec.property_type == "3br_house"
    assert rec.median_weekly_rent == 960
    assert rec.overall_score == 70.0


def test_payload_without_rent_keeps_earlier_rent() -> None:
    commute = _suburb_payload("carlton-north", "Carlton North", 0)
    del commute["property_type"], commute["median_weekly_rent"]
    registry = _static_registry(search=_CARLTON_NORTH_SEARCH, commute={"suburb": commute})
    llm = FakeLLMClient(
        [
            _tool_response(ToolCall("t1", "search", {})),
            _tool_response(ToolCall("t2", "commute", {})),
            _text_response("Carlton North."),
        ]
    )

    (rec,) = AgentOrchestrator(llm, registry).run(message="hi").recommendations

    assert rec.property_type == "1br_flat"
    assert rec.median_weekly_rent == 490


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("I recommend Carlton North, 18 min to Melbourne CBD.", ["carlton-north"]),
        ("Brunswick East, then Brunswick.", ["brunswick-east", "brunswick"]),
        ("North Melbourne is 10 min from the Melbourne CBD.", ["north-melbourne"]),
        (
            "Here are the best Melbourne suburbs within 15 minutes: Parkville and Carlton.",
            ["parkville", "carlton"],
        ),
        (
            "Among suburbs in Melbourne near Melbourne's CBD, Carlton North stands out.",
            ["carlton-north"],
        ),
        ("Melbourne (3000) suits you; so does Carlton (3053).", ["melbourne", "carlton"]),
    ],
)
def test_recommendations_match_whole_longest_names(answer: str, expected: list[str]) -> None:
    suburb_specs = [
        ("Melbourne", "3000"),
        ("North Melbourne", "3051"),
        ("Parkville", "3052"),
        ("Carlton", "3053"),
        ("Carlton North", "3054"),
        ("Brunswick", "3056"),
        ("Brunswick East", "3057"),
    ]
    suburbs = [
        {**_suburb_payload(name.lower().replace(" ", "-"), name, 500), "postcode": postcode}
        for name, postcode in suburb_specs
    ]
    registry = _static_registry(search={"suburbs": suburbs})
    llm = FakeLLMClient([_tool_response(ToolCall("t1", "search", {})), _text_response(answer)])

    result = AgentOrchestrator(llm, registry).run(message="hi")

    assert [rec.slug for rec in result.recommendations] == expected


def test_fallback_answer_header_does_not_recommend_melbourne() -> None:
    suburbs = [
        _suburb_payload("melbourne", "Melbourne", 540, score=10.0),
        _suburb_payload("carlton", "Carlton", 495, score=90.0),
    ]
    registry = _static_registry(search={"suburbs": suburbs})
    llm = FakeLLMClient([_tool_response(ToolCall("t1", "search", {})), _text_response("")])

    result = AgentOrchestrator(llm, registry, max_steps=1).run(message="hi")

    assert [rec.slug for rec in result.recommendations] == ["carlton", "melbourne"]
