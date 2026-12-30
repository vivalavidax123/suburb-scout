"""Application configuration loaded from environment variables and optional AWS SSM."""

import os
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_SSM_ENV_KEYS = frozenset({"DATABASE_URL", "REDIS_URL", "PTV_DEV_ID", "PTV_API_KEY"})


class Settings(BaseSettings):
    """Runtime settings for the Suburb Scout backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="suburb-scout", min_length=1, max_length=1024)
    app_env: Literal["local", "test", "staging", "prod"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/suburb_scout"
    redis_url: str = "redis://localhost:6379/0"

    aws_region: str = "ap-southeast-2"
    aws_profile: str | None = None
    bedrock_model_id: str = "amazon.nova-micro-v1:0"
    bedrock_max_tokens: int = Field(default=1024, ge=64, le=8192)

    agent_max_steps: int = Field(default=5, ge=1, le=12)
    agent_time_budget_secs: float = Field(default=22.0, gt=0.0, le=29.0)
    agent_tool_timeout_secs: float = Field(default=5.0, gt=0.0, le=20.0)

    ptv_dev_id: str | None = None
    ptv_api_key: str | None = None

    embedding_provider: Literal["local", "bedrock"] = "local"
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    embedding_dimensions: Literal[1024] = 1024

    cache_enabled: bool = True
    cache_embedding_ttl_secs: int = Field(default=604800, ge=60)
    cache_llm_ttl_secs: int = Field(default=3600, ge=60)
    cache_commute_ttl_secs: int = Field(default=900, ge=60)

    metrics_emf_enabled: bool = True
    metrics_namespace: str = Field(default="SuburbScout", min_length=1, max_length=1024)

    @field_validator("app_name")
    @classmethod
    def _validate_app_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("app_name must not be blank.")
        return cleaned

    @field_validator("metrics_namespace")
    @classmethod
    def _validate_metrics_namespace(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("metrics_namespace must not be blank.")
        if cleaned.startswith("AWS/"):
            raise ValueError("metrics_namespace must not start with 'AWS/'.")
        return cleaned


def load_ssm_parameters(
    prefix: str,
    *,
    region_name: str = "ap-southeast-2",
    client: Any | None = None,
) -> dict[str, str]:
    """Load allowlisted secret/config parameters from AWS SSM Parameter Store by path."""
    cleaned = prefix.strip().strip("/")
    if not cleaned:
        return {}
    normalized_path = f"/{cleaned}"

    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError

    ssm_client = (
        client
        if client is not None
        else boto3.client(
            "ssm",
            region_name=region_name,
            config=Config(
                connect_timeout=1,
                read_timeout=2,
                retries={"total_max_attempts": 2, "mode": "standard"},
            ),
        )
    )

    loaded: dict[str, str] = {}
    next_token: str | None = None
    try:
        while True:
            kwargs: dict[str, Any] = {
                "Path": normalized_path,
                "Recursive": True,
                "WithDecryption": True,
            }
            if next_token is not None:
                kwargs["NextToken"] = next_token
            response = ssm_client.get_parameters_by_path(**kwargs)
            for param in response.get("Parameters", []):
                raw_name = str(param.get("Name", ""))
                env_key = raw_name.rsplit("/", 1)[-1].upper()
                if env_key in ALLOWED_SSM_ENV_KEYS and "Value" in param:
                    loaded[env_key] = str(param["Value"])
            next_token = response.get("NextToken")
            if not next_token:
                break
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError("Failed to load configuration from AWS SSM Parameter Store.") from exc

    return loaded


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (precedence: process env -> SSM -> .env)."""
    prefix = os.environ.get("SSM_PARAMETER_PREFIX", "").strip()
    if not prefix:
        return Settings()

    region = os.environ.get("AWS_REGION", "ap-southeast-2").strip() or "ap-southeast-2"
    ssm_values = load_ssm_parameters(prefix, region_name=region)
    overrides: dict[str, Any] = {
        key.lower(): value for key, value in ssm_values.items() if key not in os.environ
    }
    return Settings(**overrides)
