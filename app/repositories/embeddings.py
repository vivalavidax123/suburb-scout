"""Bedrock Titan Embeddings V2 adapter and offline token-level feature hashing adapter."""

import hashlib
import json
import math
import re
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.domain.errors import ServiceUnavailableError
from app.domain.rag import EMBEDDING_DIMENSIONS

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DeterministicHashEmbeddingClient:
    """Offline unit-normalized 1024-dim embedding using token-level signed feature hashing."""

    def __init__(
        self,
        *,
        dimensions: int = EMBEDDING_DIMENSIONS,
        model_id: str = "local-hash-v1",
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive.")
        self._dimensions = dimensions
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return (0.0,) * self._dimensions

        features = list(tokens)
        if len(tokens) > 1:
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        vec = [0.0] * self._dimensions
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return (0.0,) * self._dimensions
        return tuple(v / norm for v in vec)


class BedrockTitanEmbeddingClient:
    """Amazon Bedrock Titan Embeddings V2 adapter bounded under tool timeout budgets."""

    def __init__(
        self,
        *,
        model_id: str = "amazon.titan-embed-text-v2:0",
        dimensions: int = EMBEDDING_DIMENSIONS,
        region_name: str = "ap-southeast-2",
        profile_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._model_id = model_id
        self._dimensions = dimensions
        if client is not None:
            self._client = client
        else:
            session = boto3.Session(profile_name=profile_name, region_name=region_name)
            self._client = session.client(
                "bedrock-runtime",
                config=Config(
                    retries={"total_max_attempts": 1, "mode": "standard"},
                    connect_timeout=1,
                    read_timeout=3,
                ),
            )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        body = json.dumps(
            {
                "inputText": text,
                "dimensions": self._dimensions,
                "normalize": True,
            }
        )
        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=body,
            )
            payload = json.loads(response["body"].read().decode("utf-8"))
        except (ClientError, BotoCoreError, ValueError, KeyError, OSError) as exc:
            raise ServiceUnavailableError(
                "Embedding inference service is temporarily unavailable."
            ) from exc

        raw_embedding = payload.get("embedding")
        if not isinstance(raw_embedding, list) or len(raw_embedding) != self._dimensions:
            raise ServiceUnavailableError("Embedding service returned an unexpected vector shape.")

        return tuple(float(v) for v in raw_embedding)
