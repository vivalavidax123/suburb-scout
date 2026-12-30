"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
