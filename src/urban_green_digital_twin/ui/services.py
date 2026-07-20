"""UI application service delegating all numerical work to the simulation service."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import ValidationError

from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.domain.models import (
    SimulationArtifactManifest,
    SimulationConfig,
    SimulationInput,
    SimulationMetrics,
    SimulationResult,
    TreePlacement,
    UrbanScenario,
)
from urban_green_digital_twin.events import (
    EventError,
    EventStatus,
    EventType,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)
from urban_green_digital_twin.persistence import save_result, verify_manifest
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout, scenario_fingerprint
from urban_green_digital_twin.simulation import generate_weather, run_simulation
from urban_green_digital_twin.ui.view_models import (
    RunSelection,
    SimulationView,
    UiError,
    UiRunBundle,
)

DEFAULT_SCENARIO = Path("data/scenarios/demo_city_square.json")
DEFAULT_LAYOUT = Path("data/layouts/example_tree_layout.json")
_WINDOWS_PRIVATE_PATH = re.compile(r"[A-Za-z]:[\\/][^\s]+")


def build_cache_key(
    scenario: UrbanScenario,
    layout_path: Path | None,
    selection: RunSelection,
    backend: SimulationBackend,
    seed: int,
    hot_threshold_c: float,
) -> str:
    """Hash every input that may influence simulation or visible metrics."""
    layout_hash = "none"
    if layout_path is not None:
        layout_hash = hashlib.sha256(layout_path.read_bytes()).hexdigest()
    payload = {
        "scenario": scenario_fingerprint(scenario),
        "layout": layout_hash,
        "selection": selection.value,
        "backend": backend.value,
        "seed": seed,
        "config": {
            **scenario.default_config.model_dump(mode="json"),
            "backend": backend.value,
            "seed": seed,
            "hot_threshold_c": hot_threshold_c,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_error(error: Exception, code: str) -> UiError:
    message = _WINDOWS_PRIVATE_PATH.sub("[lokaler Pfad]", str(error))
    return UiError(
        code=code,
        message=message or "Unbekannter lokaler Fehler",
        remediation="Eingaben und lokale Schreibrechte prüfen; das Backend wird nicht gewechselt.",
        technical_detail=type(error).__name__,
    )


class _EventRecorder:
    def __init__(self, run_id: str, path: Path, start_sequence: int = 0) -> None:
        self.run_id = run_id
        self.path = path
        self.sequence = start_sequence
        self.events: list[RunEvent] = []
        self.terminal = TerminalEventSink()
        self.jsonl = JsonlEventSink(path)

    def emit(self, **values: object) -> RunEvent:
        event = RunEvent.model_validate(
            {"run_id": self.run_id, "sequence_no": self.sequence, **values}
        )
        self.sequence += 1
        self.events.append(event)
        self.terminal.emit(event)
        self.jsonl.emit(event)
        return event


class SimulationUiService:
    """Run or load deterministic simulations for UI consumption with no fallback."""

    def __init__(self, run_directory: Path = Path("runs")) -> None:
        self.run_directory = Path(run_directory)

    def execute(
        self,
        *,
        selection: RunSelection,
        backend: SimulationBackend,
        seed: int,
        hot_threshold_c: float,
        scenario_path: Path = DEFAULT_SCENARIO,
        layout_path: Path = DEFAULT_LAYOUT,
    ) -> UiRunBundle:
        """Execute only through ``run_simulation`` and persist portable run artifacts."""
        run_id = f"ui-{uuid4().hex[:12]}"
        run_root: Path | None = None
        try:
            scenario = load_scenario(scenario_path)
            config = SimulationConfig.model_validate(
                {
                    **scenario.default_config.model_dump(),
                    "backend": backend,
                    "seed": seed,
                    "hot_threshold_c": hot_threshold_c,
                }
            )
            layout = load_tree_layout(layout_path)
            run_root = self.run_directory / "ui" / run_id
            run_root.mkdir(parents=True, exist_ok=False)
            baseline, baseline_events, next_sequence = self._run_one(
                run_id=run_id,
                label="baseline",
                scenario=scenario,
                config=config,
                additional_trees=(),
                comparison=None,
                run_root=run_root,
                sequence=0,
            )
            layout_view: SimulationView | None = None
            layout_events: tuple[RunEvent, ...] = ()
            if selection is not RunSelection.BASELINE:
                layout_view, layout_events, _ = self._run_one(
                    run_id=run_id,
                    label="layout",
                    scenario=scenario,
                    config=config,
                    additional_trees=layout,
                    comparison=baseline.result.temperatures_c,
                    run_root=run_root,
                    sequence=next_sequence,
                )
            return UiRunBundle(
                run_id=run_id,
                selection=selection,
                baseline=baseline,
                layout=layout_view,
                events=(*baseline_events, *layout_events),
            )
        except (OSError, ValueError, ValidationError, RuntimeError) as error:
            code = "UI_SIMULATION_FAILED"
            if "BACKEND" in str(error).upper():
                code = "BACKEND_UNAVAILABLE"
            safe = _safe_error(error, code)
            existing_events: list[RunEvent] = []
            if run_root is not None and run_root.is_dir():
                for event_log in sorted(run_root.glob("*/event_log.jsonl")):
                    existing_events.extend(
                        RunEvent.model_validate_json(line)
                        for line in event_log.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    )
            failure = RunEvent(
                run_id=run_id,
                sequence_no=len(existing_events),
                agent_name="simulation_engine",
                event_type=EventType.RUN_FAILED,
                status=EventStatus.FAILED,
                task_summary="UI-Simulationsauftrag fehlgeschlagen",
                error=EventError(code=code, message=safe.message),
                metadata={"component": "ui_simulation_service"},
            )
            TerminalEventSink().emit(failure)
            return UiRunBundle(
                run_id=run_id,
                selection=selection,
                baseline=None,
                layout=None,
                events=(*existing_events, failure),
                error=safe,
            )

    def _run_one(
        self,
        *,
        run_id: str,
        label: str,
        scenario: UrbanScenario,
        config: SimulationConfig,
        additional_trees: tuple[TreePlacement, ...],
        comparison: np.ndarray | None,
        run_root: Path,
        sequence: int,
    ) -> tuple[SimulationView, tuple[RunEvent, ...], int]:
        output = run_root / label
        output.mkdir(parents=True)
        recorder = _EventRecorder(run_id, output / "event_log.jsonl", sequence)
        loaded = recorder.emit(
            agent_name="simulation_engine",
            event_type=EventType.RUN_STATE_CHANGED,
            status=EventStatus.SUCCEEDED,
            task_summary=f"Synthetisches Szenario geladen: {scenario.name}",
            metadata={"scenario_id": scenario.scenario_id, "component": "scenario_loader"},
        )
        prepared = recorder.emit(
            agent_name="simulation_engine",
            event_type=EventType.SIMULATION_PROGRESS,
            status=EventStatus.STARTED,
            task_summary=f"Simulation {label} vorbereitet",
            parent_event_id=loaded.event_id,
            metadata={"backend": config.backend.value, "seed": config.seed},
        )
        request = SimulationInput(
            scenario=scenario,
            layout_id=DEFAULT_LAYOUT.stem if additional_trees else None,
            additional_trees=additional_trees,
            config=config,
            weather=generate_weather(config),
        )
        started = time.perf_counter()
        try:
            result = run_simulation(request, comparison)
        except (ValueError, RuntimeError) as error:
            recorder.emit(
                agent_name="simulation_engine",
                event_type=EventType.RUN_FAILED,
                status=EventStatus.FAILED,
                task_summary=f"Simulation {label} fehlgeschlagen",
                parent_event_id=prepared.event_id,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error=EventError(code="SIMULATION_FAILED", message=_safe_error(error, "x").message),
            )
            raise
        compiled = recorder.emit(
            agent_name="simulation_engine",
            event_type=EventType.SIMULATION_PROGRESS,
            status=EventStatus.SUCCEEDED,
            task_summary=f"{config.backend.value.upper()}-Kern bereit",
            parent_event_id=prepared.event_id,
            duration_ms=round(result.compile_duration_ms),
            metadata={"component": "simulation_backend", "device": result.device},
        )
        executed = recorder.emit(
            agent_name="simulation_engine",
            event_type=EventType.SIMULATION_PROGRESS,
            status=EventStatus.SUCCEEDED,
            task_summary=f"Simulation {label} ausgeführt",
            parent_event_id=compiled.event_id,
            duration_ms=round(result.execution_duration_ms),
            metadata={"component": "simulation_service"},
        )
        recorder.emit(
            agent_name="simulation_engine",
            event_type=EventType.RUN_COMPLETED,
            status=EventStatus.SUCCEEDED,
            task_summary=f"Kennzahlen für {label} berechnet",
            parent_event_id=executed.event_id,
            duration_ms=int((time.perf_counter() - started) * 1000),
            metadata={"component": "metrics", "modeled_quantity": result.modeled_quantity},
        )
        save_result(output, run_id, request, result)
        return (
            SimulationView(
                label=label,
                scenario=scenario,
                result=result,
                additional_trees=additional_trees,
                artifact_directory=f"ui/{run_id}/{label}",
            ),
            tuple(recorder.events),
            recorder.sequence,
        )

    def load_stored_run(self, directory: Path) -> SimulationView:
        """Load a complete run below the configured root without exposing arbitrary paths."""
        root = self.run_directory.resolve()
        candidate = Path(directory).resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError("PATH_NOT_ALLOWED: stored run must be below RUN_DIRECTORY")
        if not verify_manifest(candidate):
            raise ValueError("ARTIFACT_INVALID: manifest verification failed")
        manifest = SimulationArtifactManifest.model_validate_json(
            (candidate / "manifest.json").read_text(encoding="utf-8")
        )
        scenario = UrbanScenario.model_validate_json(
            (candidate / "scenario_snapshot.json").read_text(encoding="utf-8")
        )
        metrics = SimulationMetrics.model_validate_json(
            (candidate / "metrics.json").read_text(encoding="utf-8")
        )
        with np.load(candidate / "temperatures.npz") as payload:
            temperatures = np.asarray(payload["temperatures_c"], dtype=np.float32)
            hours = tuple(float(item) for item in payload["hours"])
        with np.load(candidate / "shadow_fields.npz") as payload:
            combined = np.asarray(payload["combined_shadow_fraction"], dtype=np.float32)
            building = np.asarray(payload["building_shadow_fraction"], dtype=np.float32)
            tree = np.asarray(payload["tree_shadow_fraction"], dtype=np.float32)
        result = SimulationResult(
            scenario_id=manifest.scenario_id,
            backend=manifest.backend,
            seed=manifest.seed,
            dtype="float32",
            device="stored-artifact",
            hours=hours,
            temperatures_c=temperatures,
            combined_shadow_fraction=combined,
            building_shadow_fraction=building,
            tree_shadow_fraction=tree,
            metrics=metrics,
            compile_duration_ms=0,
            execution_duration_ms=0,
        )
        trees = load_tree_layout(DEFAULT_LAYOUT) if manifest.layout_id else ()
        return SimulationView(
            label="layout" if manifest.layout_id else "baseline",
            scenario=scenario,
            result=result,
            additional_trees=trees,
            artifact_directory=str(candidate.relative_to(root)).replace("\\", "/"),
        )
