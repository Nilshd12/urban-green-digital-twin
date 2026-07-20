"""Local Streamlit import, AppTest and launcher smoke tests."""

from __future__ import annotations

import socket
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.ui import launcher


@pytest.mark.integration
def test_ui_010_streamlit_app_imports_and_constructs_main_components() -> None:
    """UI-010: headless Streamlit construction has no import/configuration exception."""
    app = AppTest.from_file("src/urban_green_digital_twin/ui/app.py")
    app.run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "Urban Green Digital Twin"
    assert any("Demonstrationsmodell" in item.value for item in app.markdown)
    assert any(button.label == "Simulation starten" for button in app.button)


@pytest.mark.integration
def test_ui_005_streamlit_baseline_flow_constructs_results_without_exception() -> None:
    """UI-005/010: a real NumPy baseline reaches metrics, events and exports headlessly."""
    app = AppTest.from_file("src/urban_green_digital_twin/ui/app.py")
    app.run(timeout=20)
    app.selectbox[1].select("numpy")
    app.button[0].click()
    app.run(timeout=30)
    assert not app.exception
    assert len(app.metric) >= 9
    assert any(item.label == "Kennzahlen als JSON" for item in app.get("download_button"))
    assert any("System- und Simulationsereignisse" in item.value for item in app.subheader)


@pytest.mark.integration
def test_run_001_ui_console_entry_and_secret_free_headless_command_exist() -> None:
    """RUN-001: package entry point starts the installed local app module."""
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"]["urban-green-ui"] == (
        "urban_green_digital_twin.ui.launcher:main"
    )
    command = launcher.streamlit_command(Settings(_env_file=None), headless=True)
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert "--server.headless" in command
    assert "true" in command
    assert not any("GOOGLE_API_KEY" in part for part in command)


@pytest.mark.integration
def test_run_003_launcher_reports_port_conflict_without_fallback(capsys) -> None:
    """RUN-003: occupied configured ports fail before a child starts."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        code = launcher.main(["--headless", "--port", str(port)])
    captured = capsys.readouterr()
    assert code == 2
    assert "UI_PORT_IN_USE" in captured.err
    assert str(port) in captured.err


@pytest.mark.integration
def test_run_002_start_scripts_delegate_to_same_console_entry() -> None:
    """RUN-002: Windows and POSIX wrappers contain no alternate implementation."""
    for path in (Path("scripts/start_ui.ps1"), Path("scripts/start_ui.sh")):
        content = path.read_text(encoding="utf-8")
        assert "urban-green-ui" in content
        assert "install" not in content.casefold()
