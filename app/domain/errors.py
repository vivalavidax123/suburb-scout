"""Framework-agnostic application error hierarchy mapped to RFC 9457 responses."""

PROBLEM_TYPE_BASE = "https://suburb-scout.dev/problems"


class AppError(Exception):
    """Base structured error translated to an RFC 9457 Problem Details response."""

    def __init__(
        self,
        *,
        status_code: int,
        problem_type: str,
        title: str,
        detail: str,
        headers: dict[str, str] | None = None,
        extra: dict[str, object] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.problem_type = problem_type
        self.title = title
        self.detail = detail
        self.headers = headers or {}
        self.extra = extra or {}


class UnauthorizedError(AppError):
    """Raised when an API key is missing, unknown, or revoked."""

    def __init__(self, detail: str = "Invalid or missing API key.") -> None:
        super().__init__(
            status_code=401,
            problem_type=f"{PROBLEM_TYPE_BASE}/unauthorized",
            title="Unauthorized",
            detail=detail,
            headers={"WWW-Authenticate": "ApiKey"},
        )


class NotFoundError(AppError):
    """Raised when a requested domain resource does not exist."""

    def __init__(self, detail: str = "Requested resource was not found.") -> None:
        super().__init__(
            status_code=404,
            problem_type=f"{PROBLEM_TYPE_BASE}/not-found",
            title="Not Found",
            detail=detail,
        )


class RateLimitExceededError(AppError):
    """Raised when a client exhausts its token bucket."""

    def __init__(self, *, limit: int, retry_after_secs: int) -> None:
        retry_after = max(1, retry_after_secs)
        super().__init__(
            status_code=429,
            problem_type=f"{PROBLEM_TYPE_BASE}/rate-limit-exceeded",
            title="Rate Limit Exceeded",
            detail=f"Too many requests. Retry after {retry_after} seconds.",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": "0",
            },
        )


class ServiceUnavailableError(AppError):
    """Raised when a required backing service (PostgreSQL or Redis) is unavailable."""

    def __init__(
        self,
        detail: str = "A required backing service is temporarily unavailable.",
        *,
        extra: dict[str, object] | None = None,
    ) -> None:
        super().__init__(
            status_code=503,
            problem_type=f"{PROBLEM_TYPE_BASE}/service-unavailable",
            title="Service Unavailable",
            detail=detail,
            extra=extra,
        )
