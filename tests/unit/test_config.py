"""Unit tests for environment configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from urban_green_digital_twin.config import AppMode, McpTransport, Settings

_SETTING_NAMES = (
    "APP_MODE",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "RANDOM_SEED",
    "JAX_ENABLE_X64",
    "LOG_LEVEL",
    "RUN_DIRECTORY",
    "MCP_TRANSPORT",
    "MCP_STARTUP_TIMEOUT_SECONDS",
    "MCP_REQUEST_TIMEOUT_SECONDS",
    "MCP_OPTIMIZER_TIMEOUT_SECONDS",
    "WEB_HOST",
    "WEB_PORT",
)


@pytest.fixture(autouse=True)
def clean_settings_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent developer machine settings from affecting unit tests."""
    for name in _SETTING_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.unit
def test_demo_mode_is_valid_without_api_key() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_mode is AppMode.DEMO
    assert settings.google_api_key is None
    assert settings.random_seed == 42
    assert settings.jax_enable_x64 is False
    assert settings.mcp_transport is McpTransport.STDIO


@pytest.mark.unit
def test_live_mode_is_valid_with_api_key() -> None:
    settings = Settings(_env_file=None, app_mode="live", google_api_key="test-only-secret")

    assert settings.app_mode is AppMode.LIVE
    assert settings.google_api_key is not None
    assert settings.google_api_key.get_secret_value() == "test-only-secret"


@pytest.mark.unit
def test_live_mode_without_api_key_is_invalid() -> None:
    with pytest.raises(ValidationError, match="GOOGLE_API_KEY is required"):
        Settings(_env_file=None, app_mode="live")


@pytest.mark.unit
def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValidationError, match="app_mode"):
        Settings(_env_file=None, app_mode="automatic")


@pytest.mark.unit
def test_model_name_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")

    settings = Settings(_env_file=None)

    assert settings.gemini_model == "gemini-test-model"


@pytest.mark.unit
def test_ports_and_timeouts_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_PORT", "9123")
    monkeypatch.setenv("MCP_STARTUP_TIMEOUT_SECONDS", "7.5")
    monkeypatch.setenv("MCP_REQUEST_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("MCP_OPTIMIZER_TIMEOUT_SECONDS", "60")

    settings = Settings(_env_file=None)

    assert settings.web_port == 9123
    assert settings.mcp_startup_timeout_seconds == 7.5
    assert settings.mcp_request_timeout_seconds == 3.0
    assert settings.mcp_optimizer_timeout_seconds == 60.0


@pytest.mark.unit
def test_agt_025_optimizer_timeout_defaults_to_sixty() -> None:
    settings = Settings(_env_file=None)

    assert settings.mcp_request_timeout_seconds == 10.0
    assert settings.mcp_optimizer_timeout_seconds == 60.0


@pytest.mark.unit
@pytest.mark.parametrize("value", ["", "14.9", "181", "not-a-number"])
def test_agt_025_invalid_optimizer_timeout_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("MCP_OPTIMIZER_TIMEOUT_SECONDS", value)

    with pytest.raises(ValidationError, match="MCP_OPTIMIZER_TIMEOUT_SECONDS"):
        Settings(_env_file=None)


@pytest.mark.unit
def test_api_key_is_not_exposed_by_repr_or_safe_summary() -> None:
    secret = "phase-one-canary-secret-never-real"
    settings = Settings(_env_file=None, app_mode="live", google_api_key=secret)

    rendered = repr(settings)
    summary = str(settings.safe_summary())

    assert secret not in rendered
    assert secret not in summary
    assert summary.count("google_api_key_configured") == 1
