"""Tests for the health liveness endpoint and application settings."""

import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import __version__
from app.config import Settings
from app.main import create_app


def test_health_default_returns_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /health returns 200 OK with default liveness metadata."""
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    # Skip .env so only the declared defaults are under test.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    client = TestClient(create_app(settings=Settings()))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "suburb-scout",
        "environment": "local",
        "version": __version__,
    }


def test_health_uses_injected_settings() -> None:
    """create_app injects custom Settings into the /health dependency graph."""
    custom_settings = Settings(app_name="custom-scout", app_env="test")
    client = TestClient(create_app(settings=custom_settings))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "custom-scout",
        "environment": "test",
        "version": __version__,
    }


def test_package_version_matches_pyproject() -> None:
    """The version reported by /health matches the project metadata."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]

    assert __version__ == project["version"]


def test_settings_rejects_invalid_app_env() -> None:
    """Settings fails fast when given an unsupported environment value."""
    with pytest.raises(ValidationError):
        Settings.model_validate({"app_env": "invalid"})
