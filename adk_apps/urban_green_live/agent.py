"""Google ADK Web entry point for the development-only live trace adapter."""

from .workflow import build_root_agent

root_agent = build_root_agent()

__all__ = ["root_agent"]
