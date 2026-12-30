"""Unit tests for optional AWS SSM Parameter Store cold-start configuration loading."""

from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from app.config import get_settings, load_ssm_parameters


def test_load_ssm_parameters_noop_on_blank_prefix() -> None:
    fake_client = MagicMock()
    assert load_ssm_parameters("   ", client=fake_client) == {}
    fake_client.get_parameters_by_path.assert_not_called()


def test_load_ssm_parameters_paginates_decrypts_and_enforces_allowlist() -> None:
    fake_client = MagicMock()
    fake_client.get_parameters_by_path.side_effect = [
        {
            "Parameters": [
                {"Name": "/suburb-scout/prod/database_url", "Value": "postgresql://db"},
                {"Name": "/suburb-scout/prod/ignored_secret", "Value": "should-not-load"},
            ],
            "NextToken": "page-2",
        },
        {
            "Parameters": [
                {"Name": "/suburb-scout/prod/redis_url", "Value": "rediss://cache:6379/0"},
                {"Name": "/suburb-scout/prod/ptv_dev_id", "Value": "12345"},
            ],
        },
    ]

    result = load_ssm_parameters("suburb-scout/prod/", client=fake_client)
    assert result == {
        "DATABASE_URL": "postgresql://db",
        "REDIS_URL": "rediss://cache:6379/0",
        "PTV_DEV_ID": "12345",
    }
    first_call = fake_client.get_parameters_by_path.call_args_list[0].kwargs
    assert first_call == {
        "Path": "/suburb-scout/prod",
        "Recursive": True,
        "WithDecryption": True,
    }
    second_call = fake_client.get_parameters_by_path.call_args_list[1].kwargs
    assert second_call["NextToken"] == "page-2"


def test_load_ssm_parameters_raises_safe_runtime_error_on_aws_failure() -> None:
    fake_client = MagicMock()
    fake_client.get_parameters_by_path.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "secret-leak-check"}},
        "GetParametersByPath",
    )

    with pytest.raises(RuntimeError, match="Failed to load configuration") as exc_info:
        load_ssm_parameters("/suburb-scout/prod", client=fake_client)
    assert "secret-leak-check" not in str(exc_info.value)


def test_get_settings_merges_ssm_without_mutating_os_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("SSM_PARAMETER_PREFIX", "/suburb-scout/prod")
    monkeypatch.setenv("AWS_REGION", "ap-southeast-2")
    monkeypatch.setenv("DATABASE_URL", "postgresql://explicit-env-wins")
    monkeypatch.delenv("REDIS_URL", raising=False)

    try:
        with patch(
            "app.config.load_ssm_parameters",
            return_value={
                "DATABASE_URL": "postgresql://from-ssm",
                "REDIS_URL": "rediss://from-ssm:6379/0",
            },
        ) as mock_load:
            settings = get_settings()

        mock_load.assert_called_once_with("/suburb-scout/prod", region_name="ap-southeast-2")
        # Process env takes precedence over SSM.
        assert settings.database_url == "postgresql://explicit-env-wins"
        # Missing process env falls back to SSM without mutating os.environ.
        assert settings.redis_url == "rediss://from-ssm:6379/0"
        assert "REDIS_URL" not in __import__("os").environ
    finally:
        get_settings.cache_clear()
