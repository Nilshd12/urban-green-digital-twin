"""Local CLI, event and result-store integration tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from urban_green_digital_twin.domain.models import SimulationArtifactManifest
from urban_green_digital_twin.events import RunEvent
from urban_green_digital_twin.persistence import verify_manifest
from urban_green_digital_twin.simulate_cli import main


@pytest.mark.integration
def test_numpy_cli_writes_complete_portable_artifact_set(tmp_path: Path, capsys) -> None:
    output = tmp_path / "run"
    exit_code = main(
        [
            "--scenario",
            "data/scenarios/demo_city_square.json",
            "--backend",
            "numpy",
            "--seed",
            "42",
            "--output",
            str(output),
            "--summary",
        ]
    )
    assert exit_code == 0
    summary = capsys.readouterr().out
    assert "Modeled quantity: urban surface temperature" in summary
    assert "Demonstrationsmodell – keine reale stadtklimatische Prognose" in summary  # noqa: RUF001
    assert "p95=" in summary
    expected = {
        "manifest.json",
        "config.json",
        "scenario_snapshot.json",
        "metrics.json",
        "temperatures.npz",
        "shadow_fields.npz",
        "event_log.jsonl",
    }
    assert expected == {item.name for item in output.iterdir()}
    manifest = SimulationArtifactManifest.model_validate_json(
        (output / "manifest.json").read_text(encoding="utf-8")
    )
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["modeled_quantity"] == "modeled_urban_surface_temperature"
    assert "surface_temperature_p95_c" in metrics
    assert verify_manifest(output)
    assert manifest.project_version == "0.1.0"
    assert (manifest.grid_height, manifest.grid_width, manifest.time_step_count) == (48, 48, 25)
    assert manifest.layout_id is None
    assert all(not Path(record.path).is_absolute() for record in manifest.artifacts)
    events = [
        RunEvent.model_validate_json(line)
        for line in (output / "event_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event.sequence_no for event in events] == [0, 1]
    assert all(event.agent_name == "simulation_engine" for event in events)
    assert events[-1].status.value == "succeeded"


@pytest.mark.integration
def test_cli_rejects_existing_output_without_overwrite(tmp_path: Path, capsys) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    assert (
        main(["--scenario", "data/scenarios/demo_city_square.json", "--output", str(output)]) == 2
    )
    assert "--overwrite" in capsys.readouterr().err


@pytest.mark.integration
def test_cli_persists_failed_event_for_invalid_layout(tmp_path: Path) -> None:
    layout = tmp_path / "invalid.json"
    layout.write_text(json.dumps({"bad": True}), encoding="utf-8")
    output = tmp_path / "failed"
    code = main(
        [
            "--scenario",
            "data/scenarios/demo_city_square.json",
            "--layout",
            str(layout),
            "--backend",
            "numpy",
            "--output",
            str(output),
        ]
    )
    assert code == 1
    events = [
        RunEvent.model_validate_json(line)
        for line in (output / "event_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1].status.value == "failed"
    assert events[-1].error is not None
