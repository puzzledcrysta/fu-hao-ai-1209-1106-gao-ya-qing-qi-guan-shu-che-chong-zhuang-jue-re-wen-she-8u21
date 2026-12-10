"""Exact rational reduction contracts for multi-bank hydrogen cylinder aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class BankPartialAccum:
    """Exact-precision partial reduction over a subset or shard of cylinders."""

    bank_scope: str
    feature_dim: int
    active_count: int
    blank_or_skipped_count: int
    vetoed_count: int
    weight_sum_q: Fraction
    grad_w_q: tuple[Fraction, ...]
    grad_b_q: Fraction
    sq_error_q: Fraction
    abs_error_q: Fraction
    pred_sum_q: Fraction
    target_sum_q: Fraction
    canonical_keys: tuple[str, ...]


@dataclass(frozen=True)
class ReducedGradientBatch:
    """Finalized order-invariant gradient and thermal-rise error metrics."""

    active_count: int
    blank_or_skipped_count: int
    vetoed_count: int
    total_weight: float
    grad_weights: tuple[float, ...]
    grad_bias: float
    mse_loss: float
    mae_temp_k: float
    mean_pred_rise_k: float
    mean_measured_rise_k: float
    canonical_fingerprint: str
