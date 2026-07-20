"""Portable single-process launcher for the local Streamlit UI."""

from __future__ import annotations

import argparse
import ipaddress
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from urban_green_digital_twin.config import Settings


def build_parser() -> argparse.ArgumentParser:
    """Build launcher options used by console and portable scripts."""
    parser = argparse.ArgumentParser(prog="urban-green-ui")
    parser.add_argument("--host", help="Override WEB_HOST; only loopback is accepted")
    parser.add_argument("--port", type=int, help="Override WEB_PORT")
    parser.add_argument("--headless", action="store_true", help="Do not open a browser")
    return parser


def is_loopback_host(host: str) -> bool:
    """Accept localhost or an explicit loopback address only."""
    if host.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def port_is_available(host: str, port: int) -> bool:
    """Check the configured address without silently selecting another port."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.bind((host, port))
    except OSError:
        return False
    return True


def streamlit_command(settings: Settings, *, headless: bool) -> list[str]:
    """Return a secret-free command for the installed Streamlit module."""
    app_path = Path(__file__).with_name("app.py")
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        settings.web_host,
        "--server.port",
        str(settings.web_port),
        "--server.headless",
        str(headless).lower(),
        "--browser.gatherUsageStats",
        "false",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Start Streamlit, report port conflicts and clean up the owned child process."""
    args = build_parser().parse_args(argv)
    overrides: dict[str, object] = {}
    if args.host is not None:
        overrides["web_host"] = args.host
    if args.port is not None:
        overrides["web_port"] = args.port
    try:
        settings = Settings(**overrides)
    except ValidationError as error:
        print(f"ERROR UI_CONFIGURATION: {error}", file=sys.stderr)
        return 2
    if not is_loopback_host(settings.web_host):
        print("ERROR UI_HOST: WEB_HOST muss eine lokale Loopback-Adresse sein.", file=sys.stderr)
        return 2
    if not port_is_available(settings.web_host, settings.web_port):
        print(
            f"ERROR UI_PORT_IN_USE: Port {settings.web_port} auf {settings.web_host} ist belegt. "
            "WEB_PORT ändern oder den belegenden lokalen Prozess beenden.",
            file=sys.stderr,
        )
        return 2
    url = f"http://{settings.web_host}:{settings.web_port}"
    print(f"Urban Green Digital Twin UI startet lokal: {url}", flush=True)
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(streamlit_command(settings, headless=args.headless))
        return process.wait()
    except FileNotFoundError:
        print(
            "ERROR UI_DEPENDENCY: Streamlit fehlt. Bitte 'uv sync --locked' ausführen.",
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:
        print("UI wird beendet …", flush=True)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
