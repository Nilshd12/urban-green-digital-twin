"""Real, side-effect-contained compatibility diagnostics."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import io
import json
import os
import platform
import sys
import tempfile
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from urban_green_digital_twin.config import AppMode, Settings, load_settings
from urban_green_digital_twin.events import (
    CompositeEventSink,
    EventStatus,
    EventType,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)
from urban_green_digital_twin.mcp.health_client import run_health_roundtrip

_RUNTIME_IMPORTS = {
    "google-adk": "google.adk",
    "jax": "jax",
    "mcp": "mcp",
    "numpy": "numpy",
    "plotly": "plotly",
    "pydantic": "pydantic",
    "pydantic-settings": "pydantic_settings",
    "streamlit": "streamlit",
}


class CheckStatus(StrEnum):
    """Outcome of one diagnostic check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class DiagnosticCheck(BaseModel):
    """Serializable result of one technical check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    status: CheckStatus
    summary: str
    details: dict[str, JsonValue] = Field(default_factory=dict)


class DiagnosticReport(BaseModel):
    """Complete doctor report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checks: tuple[DiagnosticCheck, ...]

    @property
    def failed(self) -> int:
        """Return the number of failed checks."""
        return sum(check.status is CheckStatus.FAIL for check in self.checks)

    @property
    def warned(self) -> int:
        """Return the number of warning checks."""
        return sum(check.status is CheckStatus.WARN for check in self.checks)


def run_jax_smoke(settings: Settings) -> dict[str, JsonValue]:
    """JIT a tiny pure array function twice and verify deterministic CPU results."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_enable_x64", settings.jax_enable_x64)

    @jax.jit
    def transform(values: jax.Array) -> jax.Array:
        return values * jnp.float32(2.0) + jnp.float32(1.0)

    values = jnp.arange(9, dtype=jnp.float32).reshape((3, 3))
    first = np.asarray(transform(values))
    second = np.asarray(transform(values))
    if not np.array_equal(first, second):
        raise RuntimeError("repeated JAX JIT calculation produced different results")
    if first.shape != (3, 3):
        raise RuntimeError(f"unexpected JAX result shape: {first.shape}")

    backend = jax.default_backend()
    devices = [str(device) for device in jax.devices()]
    if backend != "cpu":
        raise RuntimeError(f"expected the configured CPU backend, received {backend!r}")
    if not devices:
        raise RuntimeError("JAX did not report any devices")
    return {
        "backend": backend,
        "devices": devices,
        "dtype": str(first.dtype),
        "shape": list(first.shape),
        "deterministic": True,
        "checksum": float(first.sum()),
    }


def diagnostic_echo(value: str) -> dict[str, str]:
    """Return a local value for ADK tool-registration diagnostics only."""
    return {"echo": value}


def construct_adk_agent(model_name: str) -> dict[str, JsonValue]:
    """Construct and inspect a minimal ADK object without running an agent or model."""
    from google.adk.agents import Agent
    from google.adk.models import Gemini

    description = "Local compatibility object; it must never be executed by the doctor."
    model = Gemini(model=model_name)
    agent = Agent(
        name="compatibility_probe",
        description=description,
        instruction="Do not run. This object exists only for local API compatibility checks.",
        model=model,
        tools=[diagnostic_echo],
    )
    tool_names = [
        getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__))
        for tool in agent.tools
    ]
    configured_model = getattr(agent.model, "model", None)
    if agent.name != "compatibility_probe":
        raise RuntimeError("ADK agent name was not retained")
    if agent.description != description:
        raise RuntimeError("ADK agent description was not retained")
    if configured_model != model_name:
        raise RuntimeError("ADK Gemini model name was not retained")
    if "diagnostic_echo" not in tool_names:
        raise RuntimeError("ADK did not register the local diagnostic tool")
    return {
        "agent_name": agent.name,
        "description": agent.description,
        "model": configured_model,
        "tools": tool_names,
        "executed": False,
    }


def _python_check() -> dict[str, JsonValue]:
    version = platform.python_version()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Python 3.12 is required, current version is {version}")
    return {"version": version, "implementation": platform.python_implementation()}


def _platform_check() -> dict[str, JsonValue]:
    system = platform.system()
    machine = platform.machine().lower()
    if system != "Windows":
        raise RuntimeError(f"reference platform is Windows 11, current system is {system}")
    if machine not in {"amd64", "x86_64"}:
        raise RuntimeError(f"x86-64 architecture is required, current architecture is {machine}")
    return {"system": system, "release": platform.release(), "architecture": machine}


def _dependency_import_check() -> dict[str, JsonValue]:
    for module_name in _RUNTIME_IMPORTS.values():
        importlib.import_module(module_name)
    return {"imported": list(_RUNTIME_IMPORTS)}


def installed_dependency_versions() -> dict[str, str]:
    """Return resolved versions for every central runtime dependency."""
    return {
        distribution: importlib.metadata.version(distribution) for distribution in _RUNTIME_IMPORTS
    }


def _event_check(settings: Settings) -> dict[str, JsonValue]:
    event = RunEvent(
        run_id="doctor",
        agent_name="system",
        event_type=EventType.ARTIFACT_CREATED,
        status=EventStatus.SUCCEEDED,
        task_summary="Diagnoseevent serialisiert",
        tool_input_summary={"GOOGLE_API_KEY": "never-write-this"},
        metadata={"mode": settings.app_mode.value},
    )
    terminal = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="urban-green-doctor-") as temporary_directory:
        jsonl_path = Path(temporary_directory) / "events.jsonl"
        sink = CompositeEventSink(
            [
                TerminalEventSink(terminal, settings.configured_secret_values()),
                JsonlEventSink(jsonl_path, settings.configured_secret_values()),
            ]
        )
        sink.emit(event)
        raw_line = jsonl_path.read_text(encoding="utf-8").strip()
        payload = json.loads(raw_line)
    terminal_text = terminal.getvalue()
    event_id = str(event.event_id)
    if payload["event_id"] != event_id or event_id not in terminal_text:
        raise RuntimeError("event identity differs between terminal and JSONL sinks")
    if "never-write-this" in raw_line or "never-write-this" in terminal_text:
        raise RuntimeError("diagnostic event sink exposed a sensitive value")
    return {"event_id": event_id, "jsonl_roundtrip": True, "redacted": True}


def _check_from_callable(
    name: str,
    summary: str,
    operation: Callable[[], dict[str, JsonValue]],
) -> DiagnosticCheck:
    try:
        details = operation()
    except Exception as error:  # Boundary: all failures become safe doctor results.
        return DiagnosticCheck(name=name, status=CheckStatus.FAIL, summary=str(error))
    return DiagnosticCheck(name=name, status=CheckStatus.PASS, summary=summary, details=details)


def run_doctor(mode_override: AppMode | str | None = None) -> DiagnosticReport:
    """Run all diagnostics sequentially without external model calls."""
    checks: list[DiagnosticCheck] = []

    def record(check: DiagnosticCheck) -> None:
        checks.append(check)
        print(f"[{check.status.value}] {check.name}: {check.summary}")
        if check.details:
            print(f"  details={json.dumps(check.details, ensure_ascii=False, sort_keys=True)}")

    record(_check_from_callable("python", "Python 3.12 detected", _python_check))
    record(_check_from_callable("platform", "Windows x86-64 detected", _platform_check))

    settings: Settings | None = None
    try:
        settings = load_settings(mode_override)
    except ValidationError as error:
        config_check = DiagnosticCheck(
            name="configuration",
            status=CheckStatus.FAIL,
            summary=f"configuration validation failed: {error.error_count()} error(s)",
        )
    else:
        config_check = DiagnosticCheck(
            name="configuration",
            status=CheckStatus.PASS,
            summary=f"validated {settings.app_mode.value} configuration",
            details=settings.safe_summary(),
        )
    record(config_check)

    if settings is not None:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    record(
        _check_from_callable(
            "dependency_imports",
            "all central runtime dependencies imported",
            _dependency_import_check,
        )
    )
    record(
        _check_from_callable(
            "dependency_versions",
            "resolved package versions inspected",
            installed_dependency_versions,
        )
    )

    if settings is None:
        for name in ("jax_jit", "diagnostic_event", "adk_object", "mcp_stdio"):
            record(
                DiagnosticCheck(
                    name=name,
                    status=CheckStatus.FAIL,
                    summary="not run because configuration is invalid",
                )
            )
    else:
        record(
            _check_from_callable(
                "jax_jit",
                "JAX CPU JIT is deterministic for the smoke calculation",
                lambda: run_jax_smoke(settings),
            )
        )
        record(
            _check_from_callable(
                "diagnostic_event",
                "event serialized to terminal and temporary JSONL",
                lambda: _event_check(settings),
            )
        )
        record(
            _check_from_callable(
                "adk_object",
                "ADK agent and local tool constructed without execution",
                lambda: construct_adk_agent(settings.gemini_model),
            )
        )
        record(
            _check_from_callable(
                "mcp_stdio",
                "MCP health_check completed over a separate STDIO process",
                lambda: _run_mcp_check(settings),
            )
        )

    report = DiagnosticReport(checks=tuple(checks))
    passed = len(report.checks) - report.failed - report.warned
    print(
        f"Summary: PASS={passed} WARN={report.warned} FAIL={report.failed} "
        f"TOTAL={len(report.checks)}"
    )
    return report


def _run_mcp_check(settings: Settings) -> dict[str, JsonValue]:
    response = asyncio.run(run_health_roundtrip(settings))
    return {
        "status": response.status,
        "server_name": response.server_name,
        "protocol": response.protocol,
        "process_id": response.process_id,
        "timestamp": response.timestamp.isoformat(),
        "process_cleaned_up": True,
    }
