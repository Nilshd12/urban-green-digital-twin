"""Local browser downloads for visible metrics and Plotly HTML."""

from __future__ import annotations

import csv
import io
import json

import plotly.graph_objects as go
import streamlit as st

from urban_green_digital_twin.domain.models import DISCLAIMER
from urban_green_digital_twin.ui.view_models import UiRunBundle
from urban_green_digital_twin.visualization.comparison import calculate_metric_deltas


def _export_payload(bundle: UiRunBundle) -> dict[str, object]:
    payload: dict[str, object] = {"run_id": bundle.run_id, "disclaimer": DISCLAIMER}
    if bundle.baseline is not None:
        payload["baseline"] = bundle.baseline.result.metrics.model_dump(mode="json")
    if bundle.layout is not None:
        payload["layout"] = bundle.layout.result.metrics.model_dump(mode="json")
    if bundle.baseline is not None and bundle.layout is not None:
        payload["layout_minus_baseline"] = calculate_metric_deltas(
            bundle.baseline.result.metrics, bundle.layout.result.metrics
        ).__dict__
    return payload


def _comparison_csv(bundle: UiRunBundle) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["disclaimer", DISCLAIMER, "", ""])
    writer.writerow(["metric", "baseline", "layout", "layout_minus_baseline"])
    if bundle.baseline is None or bundle.layout is None:
        view = bundle.baseline or bundle.layout
        if view is not None:
            for key, value in view.result.metrics.model_dump(mode="json").items():
                if isinstance(value, int | float | str):
                    writer.writerow([key, value, "", ""])
        return output.getvalue()
    base = bundle.baseline.result.metrics.model_dump(mode="json")
    layout = bundle.layout.result.metrics.model_dump(mode="json")
    for key in sorted(base):
        left, right = base[key], layout[key]
        if isinstance(left, int | float) and isinstance(right, int | float):
            writer.writerow([key, left, right, right - left])
    return output.getvalue()


def figure_html(current_figure: go.Figure) -> str:
    """Return a self-contained local HTML export carrying the disclaimer."""
    return (
        "<!doctype html><html lang='de'><meta charset='utf-8'><body>"
        f"<h2>{DISCLAIMER}</h2>"
        + current_figure.to_html(include_plotlyjs=True, full_html=False)
        + "</body></html>"
    )


def render_exports(bundle: UiRunBundle, current_figure: go.Figure) -> None:
    """Offer JSON, CSV and self-contained HTML without server-side free paths."""
    st.subheader("Export")
    st.caption(
        "Alle Exporte enthalten ausschließlich synthetische Resultate und den Modellhinweis."
    )
    columns = st.columns(3)
    payload = json.dumps(_export_payload(bundle), ensure_ascii=False, indent=2)
    columns[0].download_button(
        "Kennzahlen als JSON",
        payload,
        file_name=f"{bundle.run_id}-metrics.json",
        mime="application/json",
    )
    columns[1].download_button(
        "Vergleich als CSV",
        _comparison_csv(bundle),
        file_name=f"{bundle.run_id}-comparison.csv",
        mime="text/csv",
    )
    columns[2].download_button(
        "Kartenansicht als HTML",
        figure_html(current_figure),
        file_name=f"{bundle.run_id}-map.html",
        mime="text/html",
    )
