"""Agent controls and four-card cockpit smoke test."""

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.integration
def test_agent_ui_shows_demo_badge_controls_and_four_roles() -> None:
    app = AppTest.from_file("src/urban_green_digital_twin/ui/app.py")
    app.run(timeout=20)
    visible = "\n".join(
        item.value for item in [*app.markdown, *app.warning] if isinstance(item.value, str)
    )
    assert "Fallback-Demomodus – keine Live-LLM-Ausführung" in visible  # noqa: RUF001
    for role in ("Coordinator", "Urban Planner", "Auditor", "Climate Analyst"):
        assert role in visible
    assert any(button.label == "Agentenlauf starten" for button in app.button)
