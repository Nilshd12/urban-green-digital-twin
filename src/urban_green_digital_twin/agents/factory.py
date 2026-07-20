"""Factory for the four real Google ADK LlmAgent roles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.genai import types
from pydantic import BaseModel

from urban_green_digital_twin.agents.permissions import AgentRole
from urban_green_digital_twin.config import Settings

PROMPT_FILES = {
    AgentRole.COORDINATOR: "coordinator.md",
    AgentRole.URBAN_PLANNER: "planner.md",
    AgentRole.AUDITOR: "auditor.md",
    AgentRole.CLIMATE_ANALYST: "climate_analyst.md",
}


def load_role_prompt(role: AgentRole) -> str:
    """Load one versioned prompt from the installed package source tree."""
    path = Path(__file__).with_name("prompts") / PROMPT_FILES[role]
    return path.read_text(encoding="utf-8")


def create_live_llm_agent(
    role: AgentRole,
    *,
    output_schema: type[BaseModel],
    toolset: McpToolset | None,
    settings: Settings,
) -> LlmAgent:
    """Construct a constrained LlmAgent using the installed ADK 2.4 API."""
    if role is AgentRole.TECHNICAL_WORKFLOW:
        raise ValueError("technical workflow is not an LLM agent")
    model = Gemini(model=settings.gemini_model)
    return LlmAgent(
        name=role.value,
        description=f"Urban Green Digital Twin role: {role.value}",
        model=model,
        instruction=load_role_prompt(role),
        tools=[toolset] if toolset is not None else [],
        include_contents="none",
        mode="chat",
        output_schema=output_schema,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        timeout=settings.agent_llm_timeout_seconds,
        generate_content_config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=settings.agent_max_output_tokens,
        ),
    )


def role_agent_metadata(agent: LlmAgent) -> dict[str, Any]:
    """Return a secret-free test/diagnostic projection of a constructed agent."""
    return {
        "name": agent.name,
        "model": getattr(agent.model, "model", str(agent.model)),
        "toolset_count": len(agent.tools),
        "has_output_schema": agent.output_schema is not None,
    }
