"""UI adapter for the shared deterministic optimization application service."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from urban_green_digital_twin.events import (
    CompositeEventSink,
    JsonlEventSink,
    RunEvent,
    TerminalEventSink,
)
from urban_green_digital_twin.optimization.models import OptimizationConfig
from urban_green_digital_twin.optimization.result_store import save_optimization_result
from urban_green_digital_twin.optimization.service import OptimizationService
from urban_green_digital_twin.scenarios import load_scenario, load_tree_layout
from urban_green_digital_twin.ui.services import DEFAULT_LAYOUT, DEFAULT_SCENARIO
from urban_green_digital_twin.ui.view_models import OptimizationUiBundle, UiError

_PRIVATE_PATH = re.compile(r"[A-Za-z]:[\\/][^\s]+")


class _CallbackSink:
    def __init__(self, callback: Callable[[RunEvent], None]) -> None:
        self.callback = callback

    def emit(self, event: RunEvent) -> None:
        self.callback(event)


class OptimizationUiService:
    """Execute and persist optimization without duplicating business logic."""

    def __init__(self, run_directory: Path = Path("runs")) -> None:
        self.run_directory = Path(run_directory)

    def execute(
        self,
        config: OptimizationConfig,
        *,
        event_callback: Callable[[RunEvent], None] | None = None,
    ) -> OptimizationUiBundle:
        run_id = f"ui-optimization-{uuid4().hex[:12]}"
        output = self.run_directory / "optimization-ui" / run_id
        try:
            output.mkdir(parents=True, exist_ok=False)
            scenario = load_scenario(DEFAULT_SCENARIO)
            example = load_tree_layout(DEFAULT_LAYOUT)
            sinks = [TerminalEventSink(), JsonlEventSink(output / "event_log.jsonl")]
            if event_callback is not None:
                sinks.append(_CallbackSink(event_callback))
            run = OptimizationService().optimize(
                scenario,
                example,
                config,
                run_id=run_id,
                event_sink=CompositeEventSink(sinks),
            )
            save_optimization_result(output, run.result)
            return OptimizationUiBundle(
                run=run,
                artifact_directory=f"optimization-ui/{run_id}",
            )
        except (OSError, ValueError, RuntimeError, ValidationError) as error:
            message = _PRIVATE_PATH.sub("[lokaler Pfad]", str(error))
            return OptimizationUiBundle(
                run=None,
                artifact_directory=None,
                error=UiError(
                    code="OPTIMIZATION_FAILED",
                    message=message,
                    remediation=(
                        "Gewichtssumme, Budget, Baumzahl und lokale Schreibrechte prüfen. "
                        "Das numerische Backend wird nicht automatisch gewechselt."
                    ),
                    technical_detail=type(error).__name__,
                ),
            )
