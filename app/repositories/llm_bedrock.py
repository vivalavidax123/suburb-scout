"""Amazon Bedrock Converse API adapter and deterministic FakeLLMClient for testing."""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.domain.agent import (
    LLMMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from app.domain.errors import ServiceUnavailableError


def _serialize_message(message: LLMMessage) -> dict[str, Any]:
    """Convert a domain LLMMessage into a Bedrock Converse message dict."""
    blocks: list[dict[str, Any]] = []
    if message.text:
        blocks.append({"text": message.text})

    for call in message.tool_calls:
        blocks.append(
            {
                "toolUse": {
                    "toolUseId": call.tool_use_id,
                    "name": call.name,
                    "input": call.arguments,
                }
            }
        )

    for result in message.tool_results:
        blocks.append(
            {
                "toolResult": {
                    "toolUseId": result.tool_use_id,
                    "content": [{"json": result.content}],
                    "status": "error" if result.is_error else "success",
                }
            }
        )

    return {"role": message.role, "content": blocks}


def _serialize_tools(tools: Sequence[ToolSpec]) -> dict[str, Any]:
    """Convert domain ToolSpecs into Bedrock Converse toolConfig format."""
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": {"json": spec.input_schema},
                }
            }
            for spec in tools
        ]
    }


class BedrockConverseClient:
    """Amazon Bedrock Runtime Converse API adapter implementing LLMClient."""

    def __init__(
        self,
        *,
        model_id: str,
        region_name: str = "ap-southeast-2",
        profile_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._model_id = model_id
        if client is not None:
            self._client = client
        else:
            session = boto3.Session(profile_name=profile_name, region_name=region_name)
            self._client = session.client(
                "bedrock-runtime",
                config=Config(
                    retries={"total_max_attempts": 2, "mode": "adaptive"},
                    connect_timeout=5,
                    read_timeout=15,
                ),
            )

    def converse(
        self,
        *,
        messages: Sequence[LLMMessage],
        system_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Call bedrock-runtime Converse API with explicit maxTokens and adaptive retries."""
        request_kwargs: dict[str, Any] = {
            "modelId": self._model_id,
            "messages": [_serialize_message(msg) for msg in messages],
            "system": [{"text": system_prompt}],
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if tools:
            request_kwargs["toolConfig"] = _serialize_tools(tools)

        start = time.perf_counter()
        try:
            raw = self._client.converse(**request_kwargs)
        except (ClientError, BotoCoreError) as exc:
            raise ServiceUnavailableError(
                "LLM inference service is temporarily unavailable."
            ) from exc
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        output_message = raw.get("output", {}).get("message", {})
        content_blocks = output_message.get("content", [])
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in content_blocks:
            if "text" in block and isinstance(block["text"], str):
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                raw_input = tool_use.get("input")
                tool_calls.append(
                    ToolCall(
                        tool_use_id=str(tool_use["toolUseId"]),
                        name=str(tool_use["name"]),
                        arguments=raw_input if isinstance(raw_input, dict) else {},
                    )
                )

        usage_raw = raw.get("usage", {})
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("inputTokens", 0)),
            output_tokens=int(usage_raw.get("outputTokens", 0)),
        )

        return LLMResponse(
            text="\n".join(part for part in text_parts if part).strip(),
            tool_calls=tuple(tool_calls),
            stop_reason=str(raw.get("stopReason", "end_turn")),
            usage=usage,
            model_id=self._model_id,
            latency_ms=latency_ms,
        )


@dataclass(frozen=True, slots=True)
class RecordedLLMCall:
    """Captured invocation metadata for assertions in tests."""

    messages: tuple[LLMMessage, ...]
    system_prompt: str
    tools: tuple[ToolSpec, ...]
    max_tokens: int
    temperature: float


class FakeLLMClient:
    """Scripted deterministic LLMClient adapter for zero-cost unit and integration tests."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.calls: list[RecordedLLMCall] = []

    def converse(
        self,
        *,
        messages: Sequence[LLMMessage],
        system_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> LLMResponse:
        self.calls.append(
            RecordedLLMCall(
                messages=tuple(messages),
                system_prompt=system_prompt,
                tools=tuple(tools),
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )
        if self._index >= len(self._responses):
            raise RuntimeError("FakeLLMClient ran out of scripted responses.")
        response = self._responses[self._index]
        self._index += 1
        return response
