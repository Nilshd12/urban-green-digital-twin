"""Portable checksummed artifacts for deterministic optimization runs."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from urban_green_digital_twin.domain.models import DISCLAIMER, ArtifactRecord
from urban_green_digital_twin.optimization.models import (
    OptimizationArtifactManifest,
    OptimizationResult,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_optimization_result(
    output_directory: Path, result: OptimizationResult
) -> OptimizationArtifactManifest:
    """Write the required relative artifact set and checksum manifest."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    files: dict[str, object] = {
        "optimization_config.json": {
            **result.config.model_dump(mode="json"),
            "disclaimer": DISCLAIMER,
            "cost_notice": "Synthetische Demonstrationseinheiten; keine realen Angebotspreise.",
        },
        "baseline_metrics.json": result.baseline_metrics.model_dump(mode="json"),
        "example_layout_metrics.json": result.example_layout_metrics.model_dump(mode="json"),
        "optimized_layout.json": {
            "schema_version": result.schema_version,
            "layout_id": f"optimized-{result.run_id}",
            "synthetic": True,
            "trees": [tree.model_dump(mode="json") for tree in result.optimized_layout],
            "disclaimer": DISCLAIMER,
        },
        "optimized_metrics.json": result.optimized_metrics.model_dump(mode="json"),
        "objective_breakdown.json": {
            **result.objective.model_dump(mode="json"),
            "example_layout": result.example_objective.model_dump(mode="json"),
        },
        "optimization_trace.json": result.trace.model_dump(mode="json"),
        "rejected_candidates.json": [
            item.model_dump(mode="json") for item in result.rejected_candidates
        ],
    }
    for name, payload in files.items():
        _write_json(output / name, payload)
    required = (*files, "event_log.jsonl")
    missing = [name for name in required if not (output / name).is_file()]
    if missing:
        raise FileNotFoundError(f"required optimization artifacts missing: {', '.join(missing)}")
    records = tuple(
        ArtifactRecord(
            path=name,
            sha256=_checksum(output / name),
            size_bytes=(output / name).stat().st_size,
        )
        for name in required
    )
    manifest = OptimizationArtifactManifest(
        run_id=result.run_id,
        created_at=datetime.now(UTC),
        status=result.status,
        scenario_id=result.scenario_id,
        backend=result.config.backend,
        seed=result.config.seed,
        tree_count=len(result.optimized_layout),
        budget_units=result.config.budget_units,
        weights=result.config.weights,
        evaluated_layout_count=result.evaluated_layout_count,
        rejected_candidate_count=len(result.rejected_candidates),
        cache_hits=result.cache_hits,
        total_duration_ms=result.total_duration_ms,
        artifacts=records,
    )
    _write_json(output / "optimization_manifest.json", manifest.model_dump(mode="json"))
    return manifest


def verify_optimization_manifest(directory: Path) -> bool:
    """Verify safe relative paths and SHA-256 hashes for one optimization run."""
    root = Path(directory)
    manifest = OptimizationArtifactManifest.model_validate_json(
        (root / "optimization_manifest.json").read_text(encoding="utf-8")
    )
    return all(
        not Path(record.path).is_absolute()
        and ".." not in Path(record.path).parts
        and (root / record.path).is_file()
        and _checksum(root / record.path) == record.sha256
        for record in manifest.artifacts
    )
