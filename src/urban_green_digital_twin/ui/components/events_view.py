"""Safe rendering of real system and simulation events."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from urban_green_digital_twin.events import RunEvent
from urban_green_digital_twin.events.redaction import redact_event
from urban_green_digital_twin.ui.formatting import format_duration_ms

_ABSOLUTE_WINDOWS_PATH = re.compile(r"[A-Za-z]:[\\/][^\s\"']+")


@dataclass(frozen=True)
class EventRow:
    """Safe user-facing event projection."""

    time: str
    actor: str
    event_type: str
    status: str
    summary: str
    duration: str
    component: str
    error: str | None
    details_json: str


def _strip_private_paths(value: str) -> str:
    return _ABSOLUTE_WINDOWS_PATH.sub("[lokaler Pfad]", value)


def format_event(event: RunEvent) -> EventRow:
    """Redact event content and remove private absolute paths before display."""
    safe = redact_event(event)
    data = safe.model_dump(mode="json")
    details = _strip_private_paths(json.dumps(data, ensure_ascii=False, indent=2))
    summary = safe.task_summary or safe.decision_summary or safe.tool_name or "-"
    component = str(safe.metadata.get("component", safe.tool_name or "-"))
    error = _strip_private_paths(safe.error.message) if safe.error else None
    return EventRow(
        time=safe.timestamp.astimezone().strftime("%H:%M:%S"),
        actor=safe.agent_name or "system",
        event_type=safe.event_type.value,
        status=safe.status.value,
        summary=_strip_private_paths(summary),
        duration=format_duration_ms(safe.duration_ms),
        component=component,
        error=error,
        details_json=details,
    )


def load_event_log(path: Path) -> tuple[RunEvent, ...]:
    """Load a validated JSONL event log or raise a visible error."""
    if not path.is_file():
        raise FileNotFoundError("Ereignisartefakt fehlt")
    return tuple(
        RunEvent.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def render_events(events: tuple[RunEvent, ...]) -> None:
    """Render only real validated events; no agent placeholders are generated."""
    st.subheader("System- und Simulationsereignisse · Optimierung")
    if not events:
        st.caption("Noch keine realen Ereignisse vorhanden.")
        return
    rows = [format_event(event) for event in events]
    st.dataframe(
        [
            {
                "Uhrzeit": row.time,
                "Ausführer": row.actor,
                "Typ": row.event_type,
                "Status": row.status,
                "Kurzbeschreibung": row.summary,
                "Dauer": row.duration,
                "Komponente": row.component,
                "Fehler": row.error or "",
            }
            for row in rows
        ],
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Vollständige redigierte Eventobjekte"):
        for row in rows:
            st.code(row.details_json, language="json")
