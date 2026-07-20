"""Isolated JAX smoke test; this is deliberately not climate simulation logic."""

from __future__ import annotations

import pytest

from urban_green_digital_twin.config import Settings
from urban_green_digital_twin.diagnostics import run_jax_smoke


@pytest.mark.unit
def test_jax_jit_is_deterministic_on_cpu_with_float32() -> None:
    settings = Settings(_env_file=None, jax_enable_x64=False)

    result = run_jax_smoke(settings)

    assert result["backend"] == "cpu"
    assert result["dtype"] == "float32"
    assert result["shape"] == [3, 3]
    assert result["deterministic"] is True
