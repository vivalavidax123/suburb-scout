"""FastAPI application factory and ASGI entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI
from sqlalchemy import Engine

from app import __version__
from app.api.chat import router as chat_router
from app.api.errors import register_exception_handlers
from app.api.health import router as health_router
from app.api.middleware import RequestContextMiddleware
from app.api.suburbs import router as suburbs_router
from app.config import Settings, get_settings
from app.domain.agent import CommuteProvider, LLMClient
from app.domain.cache import CacheStore
from app.domain.observability import MetricsEmitter
from app.domain.ports import ApiKeyLookup, RateLimiter, ReadinessChecker
from app.domain.rag import EmbeddingClient
from app.logging import configure_logging
from app.repositories.cache import CacheMetrics
from app.repositories.db import create_session_factory
from app.repositories.metrics_emf import CloudWatchEmfEmitter, NoopMetricsEmitter
from app.services.tools import ToolRegistry


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Dispose app-owned database and Redis connections cleanly on shutdown."""
    try:
        yield
    finally:
        if getattr(application.state, "owns_engine", False):
            engine: Engine | None = getattr(application.state, "engine", None)
            if engine is not None:
                engine.dispose()
        if getattr(application.state, "owns_redis", False):
            client: redis.Redis | None = getattr(application.state, "redis_client", None)
            if client is not None:
                client.close()


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    redis_client: redis.Redis | None = None,
    rate_limiter: RateLimiter | None = None,
    api_key_store: ApiKeyLookup | None = None,
    readiness_checker: ReadinessChecker | None = None,
    llm_client: LLMClient | None = None,
    tool_registry: ToolRegistry | None = None,
    commute_provider: CommuteProvider | None = None,
    embedding_client: EmbeddingClient | None = None,
    cache_store: CacheStore | None = None,
    metrics_emitter: MetricsEmitter | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings if settings is not None else get_settings()
    configure_logging(resolved_settings.log_level)

    resolved_emitter: MetricsEmitter = (
        metrics_emitter
        if metrics_emitter is not None
        else (
            CloudWatchEmfEmitter(
                namespace=resolved_settings.metrics_namespace,
                service_name=resolved_settings.app_name,
                environment=resolved_settings.app_env,
            )
            if resolved_settings.metrics_emf_enabled
            else NoopMetricsEmitter()
        )
    )

    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        lifespan=_lifespan,
    )
    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: settings

    application.state.settings = resolved_settings
    application.state.engine = engine
    application.state.owns_engine = False
    application.state.session_factory = (
        create_session_factory(engine) if engine is not None else None
    )
    application.state.redis_client = redis_client
    application.state.owns_redis = False
    application.state.rate_limiter = rate_limiter
    application.state.api_key_store = api_key_store
    application.state.readiness_checker = readiness_checker
    application.state.llm_client = llm_client
    application.state.tool_registry = tool_registry
    application.state.commute_provider = commute_provider
    application.state.embedding_client = embedding_client
    application.state.cache_store = cache_store
    application.state.explicit_cache_store = cache_store is not None
    application.state.metrics_emitter = resolved_emitter
    application.state.cache_metrics = CacheMetrics(emitter=resolved_emitter)

    register_exception_handlers(application)
    application.add_middleware(RequestContextMiddleware, metrics_emitter=resolved_emitter)

    application.include_router(health_router)
    application.include_router(suburbs_router)
    application.include_router(chat_router)
    return application


app = create_app()
