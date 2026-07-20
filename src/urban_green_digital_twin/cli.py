"""Console entry points for local technical diagnostics."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from urban_green_digital_twin.config import AppMode
from urban_green_digital_twin.diagnostics import run_doctor


def build_parser() -> argparse.ArgumentParser:
    """Build the stable, dependency-free doctor argument parser."""
    parser = argparse.ArgumentParser(
        prog="urban-green-doctor",
        description="Validate the local technical foundation without API calls.",
    )
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in AppMode],
        help="Explicitly override APP_MODE for this diagnostic run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run diagnostics and return non-zero if any required check fails."""
    args = build_parser().parse_args(argv)
    report = run_doctor(args.mode)
    return 1 if report.failed else 0
