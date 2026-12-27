"""RFC 9457 Problem Details responses and global FastAPI exception handlers."""

from http import HTTPStatus

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.domain.errors import PROBLEM_TYPE_BASE, AppError

PROBLEM_MEDIA_TYPE = "application/problem+json"

logger = structlog.get_logger("app.errors")


def _get_request_id(request: Request) -> str | None:
    request_id = getattr(request.state, "request_id", None)
    return str(request_id) if request_id is not None else None


def build_problem_response(
    *,
    request: Request,
    status_code: int,
    problem_type: str,
    title: str,
    detail: str,
    headers: dict[str, str] | None = None,
    extra: dict[str, object] | None = None,
) -> JSONResponse:
    """Build an RFC 9457 application/problem+json response."""
    payload: dict[str, object] = {
        "type": problem_type,
        "title": title,
        "status": status_code,
        "detail": detail,
        "instance": request.url.path,
    }
    request_id = _get_request_id(request)
    response_headers = dict(headers) if headers else {}
    if request_id is not None:
        payload["request_id"] = request_id
        response_headers.setdefault("X-Request-ID", request_id)
    if extra:
        payload.update(extra)

    return JSONResponse(
        status_code=status_code,
        content=payload,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=response_headers or None,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register RFC 9457 exception handlers for domain, validation, HTTP, and 500 errors."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            cause = exc.__cause__
            # DBAPI errors: log the driver message only, not the SQL statement and parameters.
            driver_error = getattr(cause, "orig", None) or cause
            logger.error(
                "request_failed",
                status_code=exc.status_code,
                detail=exc.detail,
                error_type=type(cause).__name__ if cause else None,
                error=str(driver_error) if cause else None,
                request_id=_get_request_id(request),
            )
        return build_problem_response(
            request=request,
            status_code=exc.status_code,
            problem_type=exc.problem_type,
            title=exc.title,
            detail=exc.detail,
            headers=exc.headers,
            extra=exc.extra,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return build_problem_response(
            request=request,
            status_code=422,
            problem_type=f"{PROBLEM_TYPE_BASE}/validation-error",
            title="Validation Error",
            detail="Request validation failed.",
            extra={"errors": sanitized_errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        try:
            title = HTTPStatus(exc.status_code).phrase
        except ValueError:
            title = "HTTP Error"
        detail = str(exc.detail) if exc.detail else title
        headers = {str(k): str(v) for k, v in exc.headers.items()} if exc.headers else None
        return build_problem_response(
            request=request,
            status_code=exc.status_code,
            problem_type=f"{PROBLEM_TYPE_BASE}/http-{exc.status_code}",
            title=title,
            detail=detail,
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_exception",
            error_type=type(exc).__name__,
            request_id=_get_request_id(request),
            method=request.method,
            path=request.url.path,
        )
        return build_problem_response(
            request=request,
            status_code=500,
            problem_type=f"{PROBLEM_TYPE_BASE}/internal-error",
            title="Internal Server Error",
            detail="An unexpected internal error occurred.",
        )
