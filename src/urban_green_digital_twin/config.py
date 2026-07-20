"""Typed application configuration loaded from environment variables or ``.env``."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppMode(StrEnum):
    """Supported application modes."""

    DEMO = "demo"
    LIVE = "live"


class LogLevel(StrEnum):
    """Supported structured logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class McpTransport(StrEnum):
    """Supported MCP transports."""

    STDIO = "stdio"


class Settings(BaseSettings):
    """Validated runtime settings with safe offline defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    app_mode: AppMode = Field(default=AppMode.DEMO, validation_alias="APP_MODE")
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash", validation_alias="GEMINI_MODEL")
    random_seed: int = Field(default=42, validation_alias="RANDOM_SEED")
    jax_enable_x64: bool = Field(default=False, validation_alias="JAX_ENABLE_X64")
    log_level: LogLevel = Field(default=LogLevel.INFO, validation_alias="LOG_LEVEL")
    run_directory: Path = Field(default=Path("runs"), validation_alias="RUN_DIRECTORY")
    mcp_transport: McpTransport = Field(
        default=McpTransport.STDIO,
        validation_alias="MCP_TRANSPORT",
    )
    mcp_startup_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=120,
        validation_alias="MCP_STARTUP_TIMEOUT_SECONDS",
    )
    mcp_request_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        le=120,
        validation_alias="MCP_REQUEST_TIMEOUT_SECONDS",
    )
    mcp_optimizer_timeout_seconds: float = Field(
        default=60.0,
        ge=15,
        le=180,
        validation_alias="MCP_OPTIMIZER_TIMEOUT_SECONDS",
    )
    web_host: str = Field(default="127.0.0.1", validation_alias="WEB_HOST")
    web_port: int = Field(default=8501, ge=1, le=65535, validation_alias="WEB_PORT")
    agent_max_llm_calls: int = Field(default=8, ge=1, le=8, validation_alias="AGENT_MAX_LLM_CALLS")
    agent_max_revisions: int = Field(default=2, ge=0, le=2, validation_alias="AGENT_MAX_REVISIONS")
    agent_llm_timeout_seconds: float = Field(
        default=60.0, gt=0, le=60, validation_alias="AGENT_LLM_TIMEOUT_SECONDS"
    )
    agent_workflow_timeout_seconds: float = Field(
        default=240.0, gt=0, le=240, validation_alias="AGENT_WORKFLOW_TIMEOUT_SECONDS"
    )
    agent_max_retries: int = Field(default=2, ge=0, le=2, validation_alias="AGENT_MAX_RETRIES")
    agent_max_output_tokens: int = Field(
        default=4096, ge=256, le=8192, validation_alias="AGENT_MAX_OUTPUT_TOKENS"
    )
    agent_heartbeat_seconds: float = Field(
        default=1.0, gt=0, le=10, validation_alias="AGENT_HEARTBEAT_SECONDS"
    )

    @field_validator("gemini_model", "web_host")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject empty model and host names with a field-specific Pydantic error."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty")
        return stripped

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Allow conventional case-insensitive log-level input."""
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def require_live_api_key(self) -> Self:
        """Require an explicit non-empty API key in live mode without changing modes."""
        key = self.google_api_key.get_secret_value() if self.google_api_key else ""
        if self.app_mode is AppMode.LIVE and not key.strip():
            raise ValueError("GOOGLE_API_KEY is required when APP_MODE=live")
        return self

    def configured_secret_values(self) -> tuple[str, ...]:
        """Return non-empty secret values solely for in-process redaction."""
        if self.google_api_key is None:
            return ()
        value = self.google_api_key.get_secret_value()
        return (value,) if value else ()

    def safe_summary(self) -> dict[str, str | int | float | bool]:
        """Return a diagnostics-safe settings summary that never includes a key value."""
        return {
            "app_mode": self.app_mode.value,
            "google_api_key_configured": bool(self.configured_secret_values()),
            "gemini_model": self.gemini_model,
            "random_seed": self.random_seed,
            "jax_enable_x64": self.jax_enable_x64,
            "log_level": self.log_level.value,
            "run_directory": str(self.run_directory),
            "mcp_transport": self.mcp_transport.value,
            "mcp_startup_timeout_seconds": self.mcp_startup_timeout_seconds,
            "mcp_request_timeout_seconds": self.mcp_request_timeout_seconds,
            "mcp_optimizer_timeout_seconds": self.mcp_optimizer_timeout_seconds,
            "web_host": self.web_host,
            "web_port": self.web_port,
            "agent_max_llm_calls": self.agent_max_llm_calls,
            "agent_max_revisions": self.agent_max_revisions,
            "agent_llm_timeout_seconds": self.agent_llm_timeout_seconds,
            "agent_workflow_timeout_seconds": self.agent_workflow_timeout_seconds,
            "agent_max_retries": self.agent_max_retries,
            "agent_max_output_tokens": self.agent_max_output_tokens,
            "agent_heartbeat_seconds": self.agent_heartbeat_seconds,
        }


def load_settings(mode_override: AppMode | str | None = None) -> Settings:
    """Load settings, optionally applying an explicit highest-priority mode override."""
    if mode_override is None:
        return Settings()
    return Settings(app_mode=mode_override)
