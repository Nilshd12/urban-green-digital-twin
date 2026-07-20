"""Portable file-based persistence for complete deterministic simulation runs."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from urban_green_digital_twin import __version__
from urban_green_digital_twin.domain.models import (
    ArtifactRecord,
    SimulationArtifactManifest,
    SimulationInput,
    SimulationResult,
)


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(_json_bytes(value))


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_fingerprint(request: SimulationInput) -> str:
    """Fingerprint all resolved scientific inputs using canonical JSON."""
    payload = request.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def save_result(
    output_directory: Path,
    run_id: str,
    request: SimulationInput,
    result: SimulationResult,
) -> SimulationArtifactManifest:
    """Write the required artifact set and a checksum manifest."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "config.json", request.config.model_dump(mode="json"))
    _write_json(output / "scenario_snapshot.json", request.scenario.model_dump(mode="json"))
    _write_json(output / "metrics.json", result.metrics.model_dump(mode="json"))
    np.savez_compressed(
        output / "temperatures.npz",
        temperatures_c=result.temperatures_c,
        hours=np.asarray(result.hours, dtype=np.float32),
    )
    np.savez_compressed(
        output / "shadow_fields.npz",
        combined_shadow_fraction=result.combined_shadow_fraction,
        building_shadow_fraction=result.building_shadow_fraction,
        tree_shadow_fraction=result.tree_shadow_fraction,
    )
    required = (
        "config.json",
        "scenario_snapshot.json",
        "metrics.json",
        "temperatures.npz",
        "shadow_fields.npz",
        "event_log.jsonl",
    )
    missing = [name for name in required if not (output / name).is_file()]
    if missing:
        raise FileNotFoundError(f"required run artifacts are missing: {', '.join(missing)}")
    records = tuple(
        ArtifactRecord(
            path=name,
            sha256=_checksum(output / name),
            size_bytes=(output / name).stat().st_size,
        )
        for name in required
    )
    manifest = SimulationArtifactManifest(
        project_version=__version__,
        run_id=run_id,
        created_at=datetime.now(UTC),
        scenario_id=request.scenario.scenario_id,
        layout_id=request.layout_id,
        backend=result.backend,
        seed=result.seed,
        grid_height=request.scenario.height,
        grid_width=request.scenario.width,
        time_step_count=len(result.hours),
        status="succeeded",
        input_fingerprint=input_fingerprint(request),
        artifacts=records,
    )
    _write_json(output / "manifest.json", manifest.model_dump(mode="json"))
    return manifest


def verify_manifest(directory: Path) -> bool:
    """Verify every manifest checksum and relative artifact path."""
    root = Path(directory)
    manifest = SimulationArtifactManifest.model_validate_json(
        (root / "manifest.json").read_text(encoding="utf-8")
    )
    return all(
        (root / record.path).is_file() and _checksum(root / record.path) == record.sha256
        for record in manifest.artifacts
    )
