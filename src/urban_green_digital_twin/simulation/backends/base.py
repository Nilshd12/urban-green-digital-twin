"""Backend result and protocol shared by JAX and NumPy implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from urban_green_digital_twin.domain.models import SimulationConfig, WeatherProfile
from urban_green_digital_twin.simulation.arrays import PreparedArrays


@dataclass(frozen=True)
class BackendResult:
    """Raw numerical output with separated setup/compile and execution timings."""

    temperatures_c: np.ndarray
    device: str
    compile_duration_ms: float
    execution_duration_ms: float


class TemperatureBackend(Protocol):
    """Contract implemented independently by each numerical backend."""

    def simulate(
        self,
        arrays: PreparedArrays,
        weather: WeatherProfile,
        shadows: np.ndarray,
        config: SimulationConfig,
    ) -> BackendResult:
        """Run one deterministic inclusive daytime simulation."""
