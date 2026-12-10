"""Contracts for adiabatic temperature-rise gradient accumulation and weight updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from h2_tube_thermal.manifold_agg.contracts import ReducedGradientBatch


@dataclass(frozen=True)
class RampModelState:
    """Current linear-ridge model parameters for hydrogen filling temperature rise."""

    weights: tuple[float, ...]
    bias: float
    step: int

    def to_dict(self) -> dict[str, Any]:
        return {"weights": list(self.weights), "bias": self.bias, "step": self.step}


@dataclass(frozen=True)
class RampUpdateConfig:
    """Hyperparameters controlling ridge penalty, gradient norm clip, and LR decay."""

    base_lr: float = 0.08
    decay_rate: float = 0.05
    min_lr: float = 1e-4
    l2_lambda: float = 1e-3
    max_grad_norm: float = 5.0


@dataclass(frozen=True)
class RampUpdateStep:
    """Complete result of one synchronized micro-batch gradient accumulation step."""

    previous_state: RampModelState
    new_state: RampModelState
    reduced_batch: ReducedGradientBatch
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    weight_delta_norm: float
    skipped_update: bool
    micro_batch_count: int
