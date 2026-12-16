"""FastAPI application factory and ASGI entrypoint."""

from fastapi import FastAPI

from app import __version__
from app.api.health import router as health_router
from app.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings if settings is not None else get_settings()
    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
    )
    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: settings

    application.include_router(health_router)
    return application


app = create_app()
