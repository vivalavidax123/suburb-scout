"""FastAPI dependencies for DB sessions, readiness probes, API key auth, and rate limiting."""

from collections.abc import Iterator
from typing import Annotated

import redis
import structlog
from fastapi import Depends, Header, Request, Response
from sqlalchemy import Engine, text
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.domain.agent import CommuteProvider, LLMClient
from app.domain.auth import ApiKeyPrincipal, hash_api_key, verify_api_key_hash
from app.domain.cache import CacheStore
from app.domain.errors import RateLimitExceededError, ServiceUnavailableError, UnauthorizedError
from app.domain.observability import MetricsEmitter
from app.domain.ports import ApiKeyLookup, RateLimiter, ReadinessChecker
from app.domain.rag import EmbeddingClient
from app.repositories.api_key_repo import ApiKeyRepository
from app.repositories.cache import (
    CacheMetrics,
    CachingCommuteProvider,
    CachingEmbeddingClient,
    CachingLLMClient,
    RedisCacheStore,
)
from app.repositories.commute import PtvCommuteProvider
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.embeddings import (
    BedrockTitanEmbeddingClient,
    DeterministicHashEmbeddingClient,
)
from app.repositories.llm_bedrock import BedrockConverseClient
from app.repositories.metrics_emf import CloudWatchEmfEmitter, NoopMetricsEmitter
from app.repositories.rate_limiter import RedisTokenBucketRateLimiter
from app.services.agent import AgentOrchestrator
from app.services.tools import ToolRegistry, build_suburb_tools

# Errors meaning PostgreSQL is unreachable; other SQLAlchemy errors are bugs and surface as 500.
DB_UNAVAILABLE_ERRORS = (OperationalError, InterfaceError, PoolTimeoutError)

logger = structlog.get_logger("app.dependencies")


def _log_readiness_failure(dependency: str, error_type: str) -> None:
    logger.warning("readiness_check_failed", dependency=dependency, error_type=error_type)


def get_or_create_engine(request: Request) -> Engine:
    """Lazily initialize and cache the SQLAlchemy engine on app.state."""
    engine: Engine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        settings: Settings = request.app.state.settings
        engine = create_db_engine(settings.database_url)
        request.app.state.engine = engine
        request.app.state.owns_engine = True
        request.app.state.session_factory = create_session_factory(engine)
    return engine


def get_or_create_session_factory(request: Request) -> sessionmaker[Session]:
    """Return the cached SQLAlchemy session factory."""
    factory: sessionmaker[Session] | None = getattr(request.app.state, "session_factory", None)
    if factory is None:
        engine = get_or_create_engine(request)
        factory = create_session_factory(engine)
        request.app.state.session_factory = factory
    return factory


def get_or_create_redis(request: Request) -> redis.Redis:
    """Lazily initialize and cache the Redis client on app.state."""
    client: redis.Redis | None = getattr(request.app.state, "redis_client", None)
    if client is None:
        settings: Settings = request.app.state.settings
        client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        request.app.state.redis_client = client
        request.app.state.owns_redis = True
    return client


def get_or_create_rate_limiter(request: Request) -> RateLimiter:
    """Return an injected RateLimiter or lazily build the Redis Lua rate limiter."""
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = RedisTokenBucketRateLimiter(get_or_create_redis(request))
        request.app.state.rate_limiter = limiter
    return limiter


def get_db_session(request: Request) -> Iterator[Session]:
    """Yield a SQLAlchemy Session per request and close it cleanly."""
    factory = get_or_create_session_factory(request)
    with factory() as session:
        yield session


class BackingServiceReadinessChecker:
    """Probes PostgreSQL (SELECT 1) and Redis (PING) for GET /ready."""

    def __init__(self, request: Request) -> None:
        self._request = request

    def check(self) -> dict[str, str]:
        checks: dict[str, str] = {}
        try:
            engine = get_or_create_engine(self._request)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["postgres"] = "ok"
        except SQLAlchemyError as exc:
            checks["postgres"] = "error"
            _log_readiness_failure("postgres", type(exc).__name__)

        try:
            client = get_or_create_redis(self._request)
            checks["redis"] = "ok" if client.ping() else "error"
        except redis.RedisError as exc:
            checks["redis"] = "error"
            _log_readiness_failure("redis", type(exc).__name__)

        return checks


def get_readiness_checker(request: Request) -> ReadinessChecker:
    """Return an injected ReadinessChecker or the default Postgres + Redis prober."""
    checker: ReadinessChecker | None = getattr(request.app.state, "readiness_checker", None)
    if checker is not None:
        return checker
    return BackingServiceReadinessChecker(request)


def _lookup_api_key(request: Request, key_hash: str) -> ApiKeyPrincipal | None:
    store: ApiKeyLookup | None = getattr(request.app.state, "api_key_store", None)
    if store is not None:
        return store.get_by_hash(key_hash)

    try:
        factory = get_or_create_session_factory(request)
        with factory() as session:
            return ApiKeyRepository(session).get_by_hash(key_hash)
    except DB_UNAVAILABLE_ERRORS as exc:
        raise ServiceUnavailableError("Authentication store is temporarily unavailable.") from exc


def require_authenticated_client(
    request: Request,
    response: Response,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> ApiKeyPrincipal:
    """Authenticate X-API-Key against hashed storage and enforce token-bucket rate limits."""
    raw_key = (x_api_key or "").strip()
    if not raw_key:
        raise UnauthorizedError()

    key_hash = hash_api_key(raw_key)
    principal = _lookup_api_key(request, key_hash)
    if (
        principal is None
        or not principal.is_active
        or not verify_api_key_hash(raw_key, principal.key_hash)
    ):
        raise UnauthorizedError()

    limiter = get_or_create_rate_limiter(request)
    decision = limiter.check(
        str(principal.id),
        capacity=principal.rate_limit_capacity,
        refill_per_sec=principal.rate_limit_refill_per_sec,
    )
    if not decision.allowed:
        raise RateLimitExceededError(
            limit=decision.limit,
            retry_after_secs=decision.retry_after_secs,
        )

    response.headers["X-RateLimit-Limit"] = str(decision.limit)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
    return principal


def get_or_create_cache_store(request: Request) -> CacheStore:
    """Return an injected CacheStore or lazily build Fail-Open RedisCacheStore."""
    store: CacheStore | None = getattr(request.app.state, "cache_store", None)
    if store is None:
        store = RedisCacheStore(get_or_create_redis(request))
        request.app.state.cache_store = store
    return store


def get_metrics_emitter(request: Request) -> MetricsEmitter:
    """Return the app-scoped MetricsEmitter (CloudWatch EMF or no-op)."""
    emitter: MetricsEmitter | None = getattr(request.app.state, "metrics_emitter", None)
    if emitter is None:
        settings: Settings = request.app.state.settings
        emitter = (
            CloudWatchEmfEmitter(
                namespace=settings.metrics_namespace,
                service_name=settings.app_name,
                environment=settings.app_env,
            )
            if settings.metrics_emf_enabled
            else NoopMetricsEmitter()
        )
        request.app.state.metrics_emitter = emitter
    return emitter


def get_cache_metrics(request: Request) -> CacheMetrics:
    """Return the app-scoped CacheMetrics instance."""
    metrics: CacheMetrics | None = getattr(request.app.state, "cache_metrics", None)
    if metrics is None:
        metrics = CacheMetrics(emitter=get_metrics_emitter(request))
        request.app.state.cache_metrics = metrics
    return metrics


def get_or_create_llm_client(request: Request) -> LLMClient:
    """Return an injected LLMClient or lazily build (and optionally cache-wrap) Bedrock."""
    client: LLMClient | None = getattr(request.app.state, "llm_client", None)
    settings: Settings = request.app.state.settings
    if client is None:
        client = BedrockConverseClient(
            model_id=settings.bedrock_model_id,
            region_name=settings.aws_region,
            profile_name=settings.aws_profile,
        )
        if settings.cache_enabled:
            client = CachingLLMClient(
                client,
                get_or_create_cache_store(request),
                model_id=settings.bedrock_model_id,
                ttl_secs=settings.cache_llm_ttl_secs,
                metrics=get_cache_metrics(request),
            )
        request.app.state.llm_client = client
    elif (
        settings.cache_enabled
        and getattr(request.app.state, "explicit_cache_store", False)
        and not isinstance(client, CachingLLMClient)
    ):
        client = CachingLLMClient(
            client,
            get_or_create_cache_store(request),
            model_id=settings.bedrock_model_id,
            ttl_secs=settings.cache_llm_ttl_secs,
            metrics=get_cache_metrics(request),
        )
        request.app.state.llm_client = client
    return client


def get_or_create_embedding_client(request: Request) -> EmbeddingClient:
    """Return an injected EmbeddingClient or lazily build (and optionally cache-wrap) one."""
    client: EmbeddingClient | None = getattr(request.app.state, "embedding_client", None)
    settings: Settings = request.app.state.settings
    if client is None:
        if settings.embedding_provider == "bedrock":
            client = BedrockTitanEmbeddingClient(
                model_id=settings.bedrock_embedding_model_id,
                dimensions=settings.embedding_dimensions,
                region_name=settings.aws_region,
                profile_name=settings.aws_profile,
            )
        else:
            client = DeterministicHashEmbeddingClient(
                dimensions=settings.embedding_dimensions,
            )
        if settings.cache_enabled:
            client = CachingEmbeddingClient(
                client,
                get_or_create_cache_store(request),
                ttl_secs=settings.cache_embedding_ttl_secs,
                metrics=get_cache_metrics(request),
            )
        request.app.state.embedding_client = client
    elif (
        settings.cache_enabled
        and getattr(request.app.state, "explicit_cache_store", False)
        and not isinstance(client, CachingEmbeddingClient)
    ):
        client = CachingEmbeddingClient(
            client,
            get_or_create_cache_store(request),
            ttl_secs=settings.cache_embedding_ttl_secs,
            metrics=get_cache_metrics(request),
        )
        request.app.state.embedding_client = client
    return client


def get_or_create_commute_provider(request: Request) -> CommuteProvider:
    """Return an injected CommuteProvider or build the PTV/baseline provider."""
    provider: CommuteProvider | None = getattr(request.app.state, "commute_provider", None)
    settings: Settings = request.app.state.settings
    if provider is None:
        provider = PtvCommuteProvider(
            dev_id=settings.ptv_dev_id,
            api_key=settings.ptv_api_key,
            timeout_secs=min(4.0, settings.agent_tool_timeout_secs),
        )
        has_ptv_creds = bool(
            (settings.ptv_dev_id or "").strip() and (settings.ptv_api_key or "").strip()
        )
        if settings.cache_enabled and has_ptv_creds:
            provider = CachingCommuteProvider(
                provider,
                get_or_create_cache_store(request),
                ttl_secs=settings.cache_commute_ttl_secs,
                metrics=get_cache_metrics(request),
            )
        request.app.state.commute_provider = provider
    elif (
        settings.cache_enabled
        and getattr(request.app.state, "explicit_cache_store", False)
        and not isinstance(provider, CachingCommuteProvider)
    ):
        provider = CachingCommuteProvider(
            provider,
            get_or_create_cache_store(request),
            ttl_secs=settings.cache_commute_ttl_secs,
            metrics=get_cache_metrics(request),
        )
        request.app.state.commute_provider = provider
    return provider


def get_agent_orchestrator(request: Request) -> AgentOrchestrator:
    """Build an AgentOrchestrator wired to the configured LLMClient and ToolRegistry."""
    settings: Settings = request.app.state.settings
    llm_client = get_or_create_llm_client(request)
    registry: ToolRegistry | None = getattr(request.app.state, "tool_registry", None)
    if registry is None:
        session_factory = get_or_create_session_factory(request)
        commute_provider = get_or_create_commute_provider(request)
        embedding_client = get_or_create_embedding_client(request)
        registry = build_suburb_tools(
            session_factory,
            commute_provider,
            embedding_client=embedding_client,
        )
        request.app.state.tool_registry = registry

    return AgentOrchestrator(
        llm_client=llm_client,
        tool_registry=registry,
        max_steps=settings.agent_max_steps,
        time_budget_secs=settings.agent_time_budget_secs,
        tool_timeout_secs=settings.agent_tool_timeout_secs,
        max_tokens=settings.bedrock_max_tokens,
    )


AuthenticatedClient = Annotated[ApiKeyPrincipal, Depends(require_authenticated_client)]
DbSession = Annotated[Session, Depends(get_db_session)]
AgentOrchestratorDep = Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)]
MetricsEmitterDep = Annotated[MetricsEmitter, Depends(get_metrics_emitter)]
