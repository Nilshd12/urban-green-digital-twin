"""Application service for deterministic simulation-based tree optimization."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from urban_green_digital_twin.domain.models import (
    SimulationConfig,
    SimulationInput,
    SimulationResult,
    TreePlacement,
    UrbanScenario,
)
from urban_green_digital_twin.events import EventStatus, EventType, RunEvent
from urban_green_digital_twin.optimization.cache import (
    LayoutEvaluationCache,
    canonical_layout_hash,
)
from urban_green_digital_twin.optimization.candidates import propose_candidate_cells
from urban_green_digital_twin.optimization.constraints import layout_cost, validate_tree_layout
from urban_green_digital_twin.optimization.greedy import best_evaluation
from urban_green_digital_twin.optimization.heat_islands import detect_heat_islands
from urban_green_digital_twin.optimization.local_search import improves
from urban_green_digital_twin.optimization.models import (
    CandidateCell,
    LayoutEvaluation,
    OptimizationConfig,
    OptimizationIteration,
    OptimizationResult,
    OptimizationStatus,
    OptimizationTrace,
    RejectedCandidate,
)
from urban_green_digital_twin.optimization.objective import calculate_objective
from urban_green_digital_twin.simulation import generate_weather, run_simulation


class EventSink(Protocol):
    """Minimal sink shared with the existing event infrastructure."""

    def emit(self, event: RunEvent) -> None:
        """Consume one validated event."""


@dataclass(frozen=True)
class OptimizationRunData:
    """Runtime result containing arrays for UI while the public summary stays portable."""

    result: OptimizationResult
    scenario: UrbanScenario
    baseline_result: SimulationResult
    example_result: SimulationResult
    optimized_result: SimulationResult
    events: tuple[RunEvent, ...]


class _EventRecorder:
    def __init__(self, run_id: str, sink: EventSink | None) -> None:
        self.run_id = run_id
        self.sink = sink
        self.events: list[RunEvent] = []

    def emit(
        self,
        event_type: EventType,
        status: EventStatus,
        summary: str,
        *,
        duration_ms: int | None = None,
        metadata: dict[str, object] | None = None,
    ) -> RunEvent:
        event = RunEvent.model_validate(
            {
                "run_id": self.run_id,
                "sequence_no": len(self.events),
                "agent_name": "deterministic_optimizer",
                "event_type": event_type,
                "status": status,
                "task_summary": summary,
                "duration_ms": duration_ms,
                "metadata": metadata or {},
            }
        )
        self.events.append(event)
        if self.sink is not None:
            self.sink.emit(event)
        return event


class _Evaluator:
    def __init__(
        self,
        scenario: UrbanScenario,
        config: OptimizationConfig,
        baseline: SimulationResult,
    ) -> None:
        self.scenario = scenario
        self.config = config
        self.baseline = baseline
        self.cache = LayoutEvaluationCache()
        self.results: dict[str, SimulationResult] = {}
        self.simulation_count = 0
        self.evaluation_durations_ms: list[float] = []
        simulation_config = SimulationConfig.model_validate(
            {
                **scenario.default_config.model_dump(),
                "backend": config.backend,
                "seed": config.seed,
                "hot_threshold_c": config.hot_threshold_c,
            }
        )
        self.simulation_config = simulation_config
        self.weather = generate_weather(simulation_config)

    def seed_baseline(self) -> LayoutEvaluation:
        """Register the already executed baseline without a duplicate simulation."""
        layout: tuple[TreePlacement, ...] = ()
        layout_hash = canonical_layout_hash(layout)
        constraint_result = validate_tree_layout(self.scenario, layout, self.config)
        objective = calculate_objective(
            self.baseline.metrics,
            self.baseline.metrics,
            self.scenario,
            layout,
            self.config,
        )
        evaluation = LayoutEvaluation(
            layout_hash=layout_hash,
            layout=layout,
            valid=True,
            constraint_result=constraint_result,
            metrics=self.baseline.metrics,
            objective=objective,
        )
        self.cache.put(evaluation)
        self.results[layout_hash] = self.baseline
        return evaluation

    def evaluate(self, layout: tuple[TreePlacement, ...]) -> LayoutEvaluation:
        layout_hash = canonical_layout_hash(layout)
        cached = self.cache.get(layout_hash)
        if cached is not None:
            return cached
        constraint_result = validate_tree_layout(self.scenario, layout, self.config)
        if not constraint_result.valid:
            evaluation = LayoutEvaluation(
                layout_hash=layout_hash,
                layout=layout,
                valid=False,
                constraint_result=constraint_result,
            )
            self.cache.put(evaluation)
            return evaluation
        started = time.perf_counter()
        request = SimulationInput(
            scenario=self.scenario,
            layout_id=f"optimized-{layout_hash[:12]}" if layout else None,
            additional_trees=layout,
            config=self.simulation_config,
            weather=self.weather,
        )
        simulation = run_simulation(request, self.baseline.temperatures_c if layout else None)
        self.simulation_count += 1
        self.evaluation_durations_ms.append((time.perf_counter() - started) * 1000)
        objective = calculate_objective(
            self.baseline.metrics,
            simulation.metrics,
            self.scenario,
            layout,
            self.config,
        )
        evaluation = LayoutEvaluation(
            layout_hash=layout_hash,
            layout=layout,
            valid=True,
            constraint_result=constraint_result,
            metrics=simulation.metrics,
            objective=objective,
        )
        self.cache.put(evaluation)
        self.results[layout_hash] = simulation
        return evaluation

    def simulate_final(self, layout: tuple[TreePlacement, ...]) -> SimulationResult:
        layout_hash = canonical_layout_hash(layout)
        existing = self.results.get(layout_hash)
        if existing is not None:
            return existing
        request = SimulationInput(
            scenario=self.scenario,
            layout_id=f"optimized-{layout_hash[:12]}",
            additional_trees=layout,
            config=self.simulation_config,
            weather=self.weather,
        )
        result = run_simulation(request, self.baseline.temperatures_c)
        self.simulation_count += 1
        self.results[layout_hash] = result
        return result


class OptimizationService:
    """Run preselection, greedy construction and bounded local swaps without LLMs."""

    def optimize(
        self,
        scenario: UrbanScenario,
        example_layout: tuple[TreePlacement, ...],
        config: OptimizationConfig,
        *,
        run_id: str | None = None,
        event_sink: EventSink | None = None,
    ) -> OptimizationRunData:
        resolved_run_id = run_id or f"optimization-{uuid4().hex[:12]}"
        recorder = _EventRecorder(resolved_run_id, event_sink)
        started = time.perf_counter()
        recorder.emit(
            EventType.OPTIMIZATION_STARTED,
            EventStatus.STARTED,
            "Deterministische Baumstandortoptimierung gestartet",
            metadata={
                "backend": config.backend.value,
                "seed": config.seed,
                "tree_count": config.tree_count,
                "budget_units": config.budget_units,
                "next_step": "baseline_evaluated",
            },
        )
        simulation_config = SimulationConfig.model_validate(
            {
                **scenario.default_config.model_dump(),
                "backend": config.backend,
                "seed": config.seed,
                "hot_threshold_c": config.hot_threshold_c,
            }
        )
        weather = generate_weather(simulation_config)
        baseline_request = SimulationInput(
            scenario=scenario,
            config=simulation_config,
            weather=weather,
        )
        baseline = run_simulation(baseline_request)
        recorder.emit(
            EventType.BASELINE_EVALUATED,
            EventStatus.SUCCEEDED,
            "Baseline einmalig simuliert und bewertet",
            duration_ms=round(baseline.compile_duration_ms + baseline.execution_duration_ms),
            metadata={
                "mean_12_18_c": baseline.metrics.mean_surface_temperature_12_18_c,
                "p95_c": baseline.metrics.surface_temperature_p95_c,
                "hot_area_m2": baseline.metrics.maximum_hot_area_m2,
                "path_temperature_c": (
                    baseline.metrics.important_path_mean_surface_temperature_12_18_c
                ),
                "next_step": "heat_islands_detected",
            },
        )
        islands = detect_heat_islands(
            scenario, baseline, threshold_c=config.hot_threshold_c, connectivity=8
        )
        recorder.emit(
            EventType.HEAT_ISLANDS_DETECTED,
            EventStatus.SUCCEEDED,
            f"{len(islands)} zusammenhängende Hitzeinseln erkannt",
            metadata={"island_count": len(islands), "next_step": "candidates_generated"},
        )
        candidates, precheck_rejected = propose_candidate_cells(scenario, baseline, config)
        rejected: list[RejectedCandidate] = list(precheck_rejected)
        recorder.emit(
            EventType.CANDIDATES_GENERATED,
            EventStatus.SUCCEEDED,
            f"{len(candidates)} Kandidaten für Detailbewertung vorausgewählt",
            metadata={
                "candidate_count": len(candidates),
                "precheck_rejected": len(precheck_rejected),
                "next_step": "greedy_round_completed",
            },
        )
        for item in precheck_rejected:
            recorder.emit(
                EventType.CANDIDATE_REJECTED,
                EventStatus.REJECTED,
                item.reason_de,
                metadata={
                    "round": 0,
                    "candidate_position": [item.position.row, item.position.col],
                    "constraint_status": "rejected",
                    "next_step": "next_candidate",
                },
            )
        evaluator = _Evaluator(scenario, config, baseline)
        baseline_evaluation = evaluator.seed_baseline()
        example_config = config.model_copy(
            update={
                "tree_count": len(example_layout),
                "budget_units": max(config.budget_units, layout_cost(example_layout, config)),
            }
        )
        example_evaluator = (
            evaluator
            if example_config == config
            else _Evaluator(scenario, example_config, baseline)
        )
        example_evaluation = example_evaluator.evaluate(example_layout)
        if not example_evaluation.valid or example_evaluation.objective is None:
            raise ValueError("Das feste Beispiel-Layout verletzt die Optimierungs-Constraints")
        example_result = example_evaluator.simulate_final(example_layout)

        current = baseline_evaluation
        current_layout: tuple[TreePlacement, ...] = ()
        iterations: list[OptimizationIteration] = []
        minimum_cost = min(config.tree_costs[item] for item in config.allowed_species)
        for round_no in range(1, config.tree_count + 1):
            round_started = time.perf_counter()
            evaluated: list[LayoutEvaluation] = []
            round_rejected = 0
            selected_cells = {(tree.position.row, tree.position.col) for tree in current_layout}
            considered_cells = 0
            for candidate in candidates:
                cell = (candidate.position.row, candidate.position.col)
                if cell in selected_cells:
                    continue
                considered_cells += 1
                if considered_cells > config.greedy_candidates_per_round:
                    break
                for species in candidate.allowed_species:
                    tree = TreePlacement(
                        tree_id=f"optimized-{round_no:02d}",
                        position=candidate.position,
                        species=species,
                    )
                    option = (*current_layout, tree)
                    remaining = config.tree_count - len(option)
                    if layout_cost(option, config) + remaining * minimum_cost > config.budget_units:
                        rejection = RejectedCandidate(
                            candidate_id=candidate.candidate_id,
                            position=candidate.position,
                            species=species,
                            round_no=round_no,
                            reason_code="BUDGET_RESERVE",
                            reason_de=(
                                "Budgetreserve für die noch fehlenden Bäume wäre nicht ausreichend."
                            ),
                        )
                        rejected.append(rejection)
                        round_rejected += 1
                        recorder.emit(
                            EventType.CANDIDATE_REJECTED,
                            EventStatus.REJECTED,
                            rejection.reason_de,
                            metadata={
                                "round": round_no,
                                "candidate_position": [
                                    candidate.position.row,
                                    candidate.position.col,
                                ],
                                "tree_species": species.value,
                                "constraint_status": "budget_reserve",
                                "next_step": "next_candidate",
                            },
                        )
                        continue
                    evaluation = evaluator.evaluate(option)
                    if not evaluation.valid:
                        rejection = RejectedCandidate(
                            candidate_id=candidate.candidate_id,
                            position=candidate.position,
                            species=species,
                            round_no=round_no,
                            reason_code="HARD_CONSTRAINT",
                            reason_de="Layoutoption verletzt mindestens eine harte Standortregel.",
                            violations=evaluation.constraint_result.violations,
                        )
                        rejected.append(rejection)
                        round_rejected += 1
                        recorder.emit(
                            EventType.CANDIDATE_REJECTED,
                            EventStatus.REJECTED,
                            rejection.reason_de,
                            metadata={
                                "round": round_no,
                                "candidate_position": [
                                    candidate.position.row,
                                    candidate.position.col,
                                ],
                                "tree_species": species.value,
                                "constraint_status": "rejected",
                                "violation_codes": [v.code.value for v in rejection.violations],
                                "next_step": "next_candidate",
                            },
                        )
                        continue
                    evaluated.append(evaluation)
                    assert evaluation.objective is not None
                    recorder.emit(
                        EventType.CANDIDATE_EVALUATED,
                        EventStatus.SUCCEEDED,
                        "Gültige Layoutoption mit echter Simulation bewertet",
                        metadata={
                            "round": round_no,
                            "candidate_position": [candidate.position.row, candidate.position.col],
                            "tree_species": species.value,
                            "constraint_status": "valid",
                            "current_score": evaluation.objective.total_score,
                            "best_score": max(
                                item.objective.total_score
                                for item in evaluated
                                if item.objective is not None
                            ),
                            "next_step": "next_candidate_or_selection",
                        },
                    )
            chosen = best_evaluation(evaluated)
            if chosen is None or chosen.objective is None:
                raise ValueError(f"Keine gültige Layoutoption in Greedy-Runde {round_no}")
            previous_score = current.objective.total_score if current.objective else 0.0
            current = chosen
            current_layout = chosen.layout
            selected_tree = current_layout[-1]
            recorder.emit(
                EventType.TREE_SELECTED,
                EventStatus.SUCCEEDED,
                f"Baum {selected_tree.species.value} an "
                f"({selected_tree.position.row}, {selected_tree.position.col}) ausgewählt",
                metadata={
                    "round": round_no,
                    "candidate_position": [selected_tree.position.row, selected_tree.position.col],
                    "tree_species": selected_tree.species.value,
                    "constraint_status": "valid",
                    "current_score": current.objective.total_score,
                    "best_score": current.objective.total_score,
                    "next_step": "greedy_round_completed",
                },
            )
            duration = (time.perf_counter() - round_started) * 1000
            iterations.append(
                OptimizationIteration(
                    phase="greedy",
                    round_no=round_no,
                    selected_tree=selected_tree,
                    score_before=previous_score,
                    score_after=current.objective.total_score,
                    evaluated_layouts=len(evaluated),
                    rejected_candidates=round_rejected,
                    duration_ms=duration,
                    decision_summary_de=(
                        "Beste gültige simulierte Option der begrenzten Vorauswahl übernommen."
                    ),
                )
            )
            recorder.emit(
                EventType.GREEDY_ROUND_COMPLETED,
                EventStatus.SUCCEEDED,
                f"Greedy-Runde {round_no} abgeschlossen",
                duration_ms=round(duration),
                metadata={
                    "round": round_no,
                    "evaluated_layouts": len(evaluated),
                    "rejected_candidates": round_rejected,
                    "best_score": current.objective.total_score,
                    "selected_tree_count": len(current_layout),
                    "next_step": "next_greedy_round"
                    if round_no < config.tree_count
                    else "local_search_started",
                },
            )

        recorder.emit(
            EventType.LOCAL_SEARCH_STARTED,
            EventStatus.STARTED,
            "Deterministische lokale Austauschsuche gestartet",
            metadata={
                "round": 0,
                "best_score": current.objective.total_score if current.objective else 0.0,
            },
        )
        for local_round in range(1, config.max_local_rounds + 1):
            round_started = time.perf_counter()
            selected_cells = {(tree.position.row, tree.position.col) for tree in current_layout}
            proposals: list[tuple[int, CandidateCell, object]] = []
            for candidate in candidates:
                if (candidate.position.row, candidate.position.col) in selected_cells:
                    continue
                for replace_index in range(len(current_layout)):
                    for species in candidate.allowed_species:
                        proposals.append((replace_index, candidate, species))
            tested: list[tuple[int, LayoutEvaluation]] = []
            for replace_index, candidate, species in proposals[: config.local_candidates_per_round]:
                replacement = TreePlacement(
                    tree_id=current_layout[replace_index].tree_id,
                    position=candidate.position,
                    species=species,
                )
                option = tuple(
                    replacement if index == replace_index else tree
                    for index, tree in enumerate(current_layout)
                )
                evaluation = evaluator.evaluate(option)
                tested.append((replace_index, evaluation))
                score = evaluation.objective.total_score if evaluation.objective else -1.0
                recorder.emit(
                    EventType.LAYOUT_SWAP_TESTED,
                    EventStatus.SUCCEEDED if evaluation.valid else EventStatus.REJECTED,
                    "Einzelner Baumtausch simuliert"
                    if evaluation.valid
                    else "Baumtausch durch harte Regel abgelehnt",
                    metadata={
                        "round": local_round,
                        "candidate_position": [candidate.position.row, candidate.position.col],
                        "tree_species": species.value,
                        "constraint_status": "valid" if evaluation.valid else "rejected",
                        "current_score": score,
                        "best_score": current.objective.total_score if current.objective else 0.0,
                        "next_step": "next_swap_or_improvement",
                    },
                )
            improving = [
                item for item in tested if improves(item[1], current, config.minimum_improvement)
            ]
            if not improving:
                break
            replace_index, best_swap = max(
                improving,
                key=lambda item: (
                    item[1].objective.total_score if item[1].objective else -1.0,
                    item[1].layout_hash,
                ),
            )
            previous = current
            current = best_swap
            current_layout = best_swap.layout
            assert current.objective is not None and previous.objective is not None
            duration = (time.perf_counter() - round_started) * 1000
            iterations.append(
                OptimizationIteration(
                    phase="local_search",
                    round_no=local_round,
                    selected_tree=current_layout[replace_index],
                    replaced_tree_id=previous.layout[replace_index].tree_id,
                    score_before=previous.objective.total_score,
                    score_after=current.objective.total_score,
                    evaluated_layouts=len(tested),
                    rejected_candidates=sum(not item[1].valid for item in tested),
                    duration_ms=duration,
                    decision_summary_de="Einzeltausch mit strikt höherem Gesamtscore übernommen.",
                )
            )
            recorder.emit(
                EventType.LAYOUT_IMPROVED,
                EventStatus.SUCCEEDED,
                f"Lokale Runde {local_round} verbessert den Score",
                duration_ms=round(duration),
                metadata={
                    "round": local_round,
                    "current_score": current.objective.total_score,
                    "best_score": current.objective.total_score,
                    "next_step": "next_local_round",
                },
            )

        if (
            len(current_layout) != config.tree_count
            or current.objective is None
            or current.metrics is None
        ):
            raise ValueError(
                "Optimierung konnte nicht die angeforderte gültige Baumanzahl erzeugen"
            )
        final_constraints = validate_tree_layout(scenario, current_layout, config)
        if not final_constraints.valid:
            raise ValueError("Finales Optimierungslayout ist unerwartet ungültig")
        optimized_result = evaluator.simulate_final(current_layout)
        total_ms = (time.perf_counter() - started) * 1000
        mean_eval = (
            sum(evaluator.evaluation_durations_ms) / len(evaluator.evaluation_durations_ms)
            if evaluator.evaluation_durations_ms
            else 0.0
        )
        result = OptimizationResult(
            run_id=resolved_run_id,
            status=OptimizationStatus.SUCCEEDED,
            scenario_id=scenario.scenario_id,
            config=config,
            baseline_metrics=baseline.metrics,
            example_layout_metrics=example_result.metrics,
            example_objective=example_evaluation.objective,
            optimized_layout=current_layout,
            optimized_metrics=optimized_result.metrics,
            objective=current.objective,
            constraint_result=final_constraints,
            trace=OptimizationTrace(iterations=tuple(iterations)),
            candidates=candidates,
            rejected_candidates=tuple(rejected),
            evaluated_layout_count=evaluator.cache.size,
            simulation_count=(
                1
                + evaluator.simulation_count
                + (example_evaluator.simulation_count if example_evaluator is not evaluator else 0)
            ),
            cache_hits=evaluator.cache.hits,
            compile_duration_ms=baseline.compile_duration_ms,
            total_duration_ms=total_ms,
            mean_evaluation_duration_ms=mean_eval,
            total_cost_units=final_constraints.total_cost_units,
        )
        recorder.emit(
            EventType.OPTIMIZATION_COMPLETED,
            EventStatus.SUCCEEDED,
            "Deterministische Optimierung erfolgreich abgeschlossen",
            duration_ms=round(total_ms),
            metadata={
                "best_score": result.objective.total_score,
                "tree_count": len(result.optimized_layout),
                "total_cost_units": result.total_cost_units,
                "evaluated_layouts": result.evaluated_layout_count,
                "rejected_candidates": len(result.rejected_candidates),
                "cache_hits": result.cache_hits,
                "next_step": "artifacts_written",
            },
        )
        recorder.emit(
            EventType.ARTIFACTS_WRITTEN,
            EventStatus.SUCCEEDED,
            "Optimierungsergebnis an den Artefaktadapter übergeben",
            metadata={"next_step": "completed"},
        )
        return OptimizationRunData(
            result=result,
            scenario=scenario,
            baseline_result=baseline,
            example_result=example_result,
            optimized_result=optimized_result,
            events=tuple(recorder.events),
        )
