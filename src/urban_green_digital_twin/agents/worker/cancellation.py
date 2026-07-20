"""Confined cancellation marker helpers."""

from pathlib import Path


def cancellation_path(output: Path) -> Path:
    return output / "cancel.requested"


def request_cancellation(output: Path) -> None:
    """Request cancellation without accepting a user-controlled child path."""
    output.resolve().mkdir(parents=True, exist_ok=True)
    cancellation_path(output).write_text("cancel\n", encoding="utf-8")
