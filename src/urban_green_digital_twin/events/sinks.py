"""Terminal, JSON Lines and composite event sinks."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from threading import Lock
from typing import Protocol, TextIO

from urban_green_digital_twin.events.models import RunEvent
from urban_green_digital_twin.events.redaction import redact_event


class EventSink(Protocol):
    """Minimal synchronous event sink contract."""

    def emit(self, event: RunEvent) -> None:
        """Persist or display one validated event."""


class TerminalEventSink:
    """Render compact UTF-8-friendly event lines without ANSI control codes."""

    def __init__(self, stream: TextIO | None = None, secrets: Iterable[str] = ()) -> None:
        self._stream = stream if stream is not None else sys.stdout
        self._secrets = tuple(secrets)

    def emit(self, event: RunEvent) -> None:
        """Write one readable event line and flush it immediately."""
        safe = redact_event(event, self._secrets)
        agent = safe.agent_name or "system"
        summary = (
            safe.error.message
            if safe.error is not None
            else safe.decision_summary or safe.task_summary or safe.tool_name or "-"
        )
        compact_summary = " ".join(summary.splitlines())
        line = (
            f"{safe.timestamp.isoformat()} "
            f"[{safe.status.value.upper()}] "
            f"agent={agent} type={safe.event_type.value} "
            f"run={safe.run_id} event={safe.event_id} {compact_summary}\n"
        )
        self._stream.write(line)
        self._stream.flush()


class JsonlEventSink:
    """Append one redacted JSON object per UTF-8 line with process-local locking."""

    def __init__(self, path: Path, secrets: Iterable[str] = ()) -> None:
        self.path = Path(path)
        self._secrets = tuple(secrets)
        self._lock = Lock()

    def emit(self, event: RunEvent) -> None:
        """Create the parent directory and durably append exactly one JSON line."""
        safe = redact_event(event, self._secrets)
        payload = json.dumps(
            safe.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())


class CompositeEventSink:
    """Forward the same event instance to every configured sink in order."""

    def __init__(self, sinks: Sequence[EventSink]) -> None:
        if not sinks:
            raise ValueError("CompositeEventSink requires at least one sink")
        self._sinks = tuple(sinks)

    def emit(self, event: RunEvent) -> None:
        """Emit an event to each sink without changing its identity."""
        for sink in self._sinks:
            sink.emit(event)
