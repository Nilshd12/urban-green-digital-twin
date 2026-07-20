"""Single-page Streamlit application for deterministic visualization."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from urban_green_digital_twin.agents.worker import (
    heartbeat_is_stale,
    request_worker_cancellation,
)
from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.domain.enums import SimulationBackend
from urban_green_digital_twin.scenarios import load_scenario
from urban_green_digital_twin.ui.agent_service import (
    load_agent_events,
    load_agent_status,
    start_agent_worker,
)
from urban_green_digital_twin.ui.components.agent_cockpit import render_agent_cockpit
from urban_green_digital_twin.ui.components.agent_controls import render_agent_controls
from urban_green_digital_twin.ui.components.agent_results import render_agent_results
from urban_green_digital_twin.ui.components.agent_timeline import render_agent_timeline
from urban_green_digital_twin.ui.components.charts_view import render_charts
from urban_green_digital_twin.ui.components.comparison_view import render_comparison
from urban_green_digital_twin.ui.components.disclaimer import render_disclaimer
from urban_green_digital_twin.ui.components.events_view import render_events
from urban_green_digital_twin.ui.components.export_view import render_exports
from urban_green_digital_twin.ui.components.header import render_header
from urban_green_digital_twin.ui.components.map_view import render_map
from urban_green_digital_twin.ui.components.metrics_view import render_metrics
from urban_green_digital_twin.ui.components.optimization_controls import (
    render_optimization_controls,
)
from urban_green_digital_twin.ui.components.optimization_progress import (
    OptimizationProgressView,
)
from urban_green_digital_twin.ui.components.optimization_results import (
    render_optimization_results,
)
from urban_green_digital_twin.ui.components.sidebar import render_sidebar
from urban_green_digital_twin.ui.optimization_service import OptimizationUiService
from urban_green_digital_twin.ui.services import (
    DEFAULT_LAYOUT,
    DEFAULT_SCENARIO,
    SimulationUiService,
    build_cache_key,
)
from urban_green_digital_twin.ui.state import (
    AGENT_OUTPUT_KEY,
    AGENT_PROCESS_KEY,
    OPTIMIZATION_RESULT_KEY,
    RESULT_KEY,
    reset_agent_run,
    reset_optimization,
    reset_results,
)
from urban_green_digital_twin.ui.styles import APP_CSS
from urban_green_digital_twin.ui.view_models import RunSelection, UiRunBundle
from urban_green_digital_twin.visualization import (
    build_difference_figure,
    build_scenario_figure,
    shared_temperature_range,
)


@st.cache_data(show_spinner=False)
def _cached_execute(
    cache_key: str,
    selection: str,
    backend: str,
    seed: int,
    hot_threshold_c: float,
    run_directory: str,
) -> UiRunBundle:
    """Cache a complete immutable result by all scientifically relevant inputs."""
    del cache_key
    return SimulationUiService(Path(run_directory)).execute(
        selection=RunSelection(selection),
        backend=SimulationBackend(backend),
        seed=seed,
        hot_threshold_c=hot_threshold_c,
        scenario_path=DEFAULT_SCENARIO,
        layout_path=DEFAULT_LAYOUT,
    )


def _render_error(bundle: UiRunBundle) -> None:
    if bundle.error is None:
        return
    st.error(f"{bundle.error.code}: {bundle.error.message}")
    st.info(bundle.error.remediation)
    if bundle.error.technical_detail:
        with st.expander("Technisches Fehlerdetail"):
            st.code(bundle.error.technical_detail)


@st.fragment(run_every=1.0)
def _render_agent_activity(output_text: str) -> None:
    """Poll persisted worker files; never execute a workflow in Streamlit's thread."""
    output = Path(output_text)
    status = load_agent_status(output)
    events = load_agent_events(output)
    cols = st.columns(7)
    cols[0].metric("Provider", status.get("provider", "-"))
    cols[1].metric("Phase", status.get("workflow_phase", "-"))
    cols[2].metric("LLM-Aufrufe", status.get("llm_call_count", 0))
    cols[3].metric("Tool-Aufrufe", status.get("tool_call_count", 0))
    cols[4].metric("Revisionen", status.get("revision_count", 0))
    cols[5].metric("Status", status.get("status", "starting"))
    cols[6].metric("Session", status.get("session_id", "-"))
    st.caption(f"Modell: {status.get('model', '-')} · Workflow: {status.get('workflow', '-')}")
    if status.get("status") in {
        "starting",
        "running",
        "waiting_for_model",
        "waiting_for_tool",
        "revising",
        "analyzing",
    }:
        if heartbeat_is_stale(output):
            st.error("WORKER_HEARTBEAT_STALE: Der Worker-Heartbeat ist veraltet.")
        else:
            st.info("Worker läuft; Aktivitätsbereich wird aus Artefakten aktualisiert.")
    render_agent_cockpit(events)
    render_agent_timeline(events)
    render_agent_results(output)


def main() -> None:
    """Compose the UI without implementing scientific logic in Streamlit."""
    st.set_page_config(
        page_title="Urban Green Digital Twin",
        page_icon="🌳",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    try:
        settings = Settings()
        scenario = load_scenario(DEFAULT_SCENARIO)
    except (OSError, ValueError, ValidationError) as error:
        st.error(f"UI_INITIALIZATION_FAILED: {error}")
        st.info("Szenariodatei und lokale .env-Konfiguration prüfen.")
        st.stop()

    sidebar = render_sidebar(scenario)
    if sidebar.reset_clicked:
        reset_results(st.session_state)
        st.rerun()
    bundle = st.session_state.get(RESULT_KEY)
    run_id = bundle.run_id if isinstance(bundle, UiRunBundle) else None
    render_header(settings, scenario, sidebar.backend, run_id)
    render_disclaimer()

    with st.sidebar:
        st.divider()
        optimization_controls = render_optimization_controls()
    if optimization_controls.reset_clicked:
        reset_optimization(st.session_state)
        st.rerun()
    if optimization_controls.start_clicked and optimization_controls.config is not None:
        progress = OptimizationProgressView(optimization_controls.config.tree_count)
        optimization_bundle = OptimizationUiService(settings.run_directory).execute(
            optimization_controls.config,
            event_callback=progress.update,
        )
        st.session_state[OPTIMIZATION_RESULT_KEY] = optimization_bundle
    optimization_bundle = st.session_state.get(OPTIMIZATION_RESULT_KEY)
    if optimization_bundle is not None:
        if optimization_bundle.succeeded and optimization_bundle.run is not None:
            render_optimization_results(optimization_bundle.run)
        elif optimization_bundle.error is not None:
            st.error(f"{optimization_bundle.error.code}: {optimization_bundle.error.message}")
            st.info(optimization_bundle.error.remediation)
    st.divider()

    with st.sidebar:
        st.divider()
        agent_controls = render_agent_controls()
    if agent_controls.reset:
        reset_agent_run(st.session_state)
        st.rerun()
    if agent_controls.start:
        process, output = start_agent_worker(agent_controls, settings.run_directory)
        st.session_state[AGENT_PROCESS_KEY] = process
        st.session_state[AGENT_OUTPUT_KEY] = str(output)
    agent_output = st.session_state.get(AGENT_OUTPUT_KEY)
    if agent_controls.cancel and isinstance(agent_output, str):
        request_worker_cancellation(Path(agent_output))
        st.warning("Abbruch angefordert; der Worker beendet den zugehörigen Ablauf kontrolliert.")
    if isinstance(agent_output, str):
        st.caption(f"Agenten-Run: {Path(agent_output).name} · Modell: {settings.gemini_model}")
        _render_agent_activity(agent_output)
    else:
        render_agent_cockpit(())
    st.divider()

    if sidebar.start_clicked:
        cache_key = build_cache_key(
            scenario,
            DEFAULT_LAYOUT if sidebar.selection is not RunSelection.BASELINE else None,
            sidebar.selection,
            sidebar.backend,
            settings.random_seed,
            sidebar.hot_threshold_c,
        )
        with st.status("Deterministische Simulation wird ausgeführt …", expanded=True) as status:
            st.write("Szenario und Konfiguration werden validiert.")
            calculated = _cached_execute(
                cache_key,
                sidebar.selection.value,
                sidebar.backend.value,
                settings.random_seed,
                sidebar.hot_threshold_c,
                str(settings.run_directory),
            )
            if calculated.succeeded:
                status.update(label="Simulation und Kennzahlen sind bereit.", state="complete")
            else:
                status.update(label="Simulation ist fehlgeschlagen.", state="error")
        st.session_state[RESULT_KEY] = calculated
        bundle = calculated

    if not isinstance(bundle, UiRunBundle):
        st.subheader("Synthetisches Demo-Szenario")
        st.plotly_chart(build_scenario_figure(scenario), use_container_width=True)
        st.info("In der Seitenleiste Baseline, Beispiel-Layout oder Vergleich wählen und starten.")
        render_events(())
        return
    if not bundle.succeeded:
        _render_error(bundle)
        render_events(bundle.events)
        return

    baseline = bundle.baseline
    layout = bundle.layout
    color_arrays = [view.result.temperatures_c for view in (baseline, layout) if view is not None]
    color_range = shared_temperature_range(*color_arrays)
    st.subheader("Stadtkarte und Zeitnavigation")
    current_figure = None
    selected_index = 0
    if bundle.selection is RunSelection.COMPARISON and baseline is not None and layout is not None:
        display = st.radio(
            "Vergleichsdarstellung",
            ["baseline", "layout", "difference"],
            format_func={
                "baseline": "Baseline",
                "layout": "Beispiel-Layout",
                "difference": "Differenz Layout - Baseline",
            }.get,
            horizontal=True,
        )
        if display == "difference":
            selected_index = st.slider(
                "Startzeit der Differenzkarte", 0, len(layout.result.hours) - 1, 18
            )
            current_figure = build_difference_figure(
                scenario,
                baseline.result,
                layout.result,
                time_index=selected_index,
                animate=True,
            )
            st.plotly_chart(current_figure, use_container_width=True)
        else:
            selected = baseline if display == "baseline" else layout
            current_figure, selected_index = render_map(
                selected, color_range=color_range, key_prefix=f"comparison-{display}"
            )
    else:
        selected = layout if bundle.selection is RunSelection.LAYOUT and layout else baseline
        if selected is not None:
            current_figure, selected_index = render_map(
                selected, color_range=color_range, key_prefix=selected.label
            )
    if current_figure is None:
        st.error("EMPTY_RESULT: Keine darstellbaren Ergebnisarrays vorhanden.")
        return

    if baseline is not None:
        render_metrics(baseline.result.metrics, label="Baseline")
    if layout is not None:
        render_metrics(layout.result.metrics, label="Beispiel-Baumlayout")
    if baseline is not None and layout is not None:
        render_comparison(baseline.result.metrics, layout.result.metrics)
    chart_results = []
    if baseline is not None:
        chart_results.append(("Baseline", baseline.result))
    if layout is not None:
        chart_results.append(("Layout", layout.result))
    reference = layout or baseline
    if reference is not None:
        render_charts(
            scenario,
            chart_results,
            selected_hour=reference.result.hours[selected_index],
        )
    render_events(bundle.events)
    render_exports(bundle, current_figure)


if __name__ == "__main__":
    main()
