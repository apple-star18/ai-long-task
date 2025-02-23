"""
LongHorizon: An open-source implementation of AlphaEvolve
"""

from longhorizon._version import __version__
from longhorizon.core.controller import LongHorizon
from longhorizon.api import (
    run_evolution,
    evolve_function,
    evolve_algorithm,
    evolve_code,
    EvolutionResult,
)

__all__ = [
    "LongHorizon",
    "__version__",
    "run_evolution",
    "evolve_function",
    "evolve_algorithm",
    "evolve_code",
    "EvolutionResult",
]
