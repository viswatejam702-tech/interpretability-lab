"""
interpretability-lab: Mechanistic interpretability instrumentation, probing,
causal interventions with negative controls, and sparse autoencoders.
"""

from __future__ import annotations

from .instrumentation import (
    ActivationCache,
    HookedTransformerWrapper,
    ModelArchitectureSummary,
)

__version__ = "0.1.0"

__all__ = [
    "ActivationCache",
    "HookedTransformerWrapper",
    "ModelArchitectureSummary",
    "__version__",
]
