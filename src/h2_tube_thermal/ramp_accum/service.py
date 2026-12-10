"""Micro-batch gradient accumulation, L2 norm clipping, and step-size decay updates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from h2_tube_thermal.bottle_stream.contracts import FEATURE_COUNT
from h2_tube_thermal.gas_scale.contracts import ScaledCylinderRecord
from h2_tube_thermal.manifold_agg.contracts import BankPartialAccum, ReducedGradientBatch
from h2_tube_thermal.manifold_agg.service import (
    finalize_reduction,
    merge_bank_partials,
    reduce_scaled_records,
    reduce_sharded_by_bank,
)
from h2_tube_thermal.ramp_accum.contracts import (
    RampModelState,
    RampUpdateConfig,
    RampUpdateStep,
)
from h2_tube_thermal.thermal_veto.contracts import ThermalVetoPolicy
from h2_tube_thermal.thermal_veto.service import (
    arbitrate_thermal_safety,
    build_veto_multiplier_map,
)


def compute_decayed_lr(step: int, config: RampUpdateConfig) -> float:
    """Compute inverse-time decayed learning rate bounded below by config.min_lr."""
    if step < 0:
        raise ValueError("step must be non-negative")
    decayed = config.base_lr / (1.0 + config.decay_rate * float(step))
    return max(config.min_lr, decayed)


def clip_gradient_vector(
    grad_weights: Sequence[float],
    grad_bias: float,
    max_grad_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Apply global L2 norm clipping to (grad_weights, grad_bias)."""
    if max_grad_norm <= 0.0:
        raise ValueError("max_grad_norm must be positive")
    sq_sum = sum(float(g) * float(g) for g in grad_weights) + float(grad_bias) * float(grad_bias)
    raw_norm = math.sqrt(sq_sum)
    if not math.isfinite(raw_norm):
        zero_w = tuple(0.0 for _ in grad_weights)
        return zero_w, 0.0, float("inf"), 0.0, True
    if raw_norm <= max_grad_norm or raw_norm == 0.0:
        return tuple(float(g) for g in grad_weights), float(grad_bias), raw_norm, raw_norm, False

    scale = max_grad_norm / raw_norm
    clipped_w = tuple(float(g) * scale for g in grad_weights)
    clipped_b = float(grad_bias) * scale
    clipped_norm = math.sqrt(
        sum(val * val for val in clipped_w) + clipped_b * clipped_b
    )
    return clipped_w, clipped_b, raw_norm, clipped_norm, True


def apply_gradient_update(
    state: RampModelState,
    reduced: ReducedGradientBatch,
    config: RampUpdateConfig | None = None,
    micro_batch_count: int = 1,
) -> RampUpdateStep:
    """Update model weights from a finalized ReducedGradientBatch."""
    if len(state.weights) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} weights, received {len(state.weights)}")
    cfg = config or RampUpdateConfig()
    lr = compute_decayed_lr(state.step, cfg)

    if reduced.active_count == 0 or reduced.total_weight <= 0.0:
        return RampUpdateStep(
            previous_state=state,
            new_state=state,
            reduced_batch=reduced,
            learning_rate=lr,
            raw_grad_norm=0.0,
            clipped_grad_norm=0.0,
            was_clipped=False,
            weight_delta_norm=0.0,
            skipped_update=True,
            micro_batch_count=micro_batch_count,
        )

    reg_grad_w = tuple(
        float(g) + cfg.l2_lambda * float(w)
        for g, w in zip(reduced.grad_weights, state.weights)
    )
    reg_grad_b = float(reduced.grad_bias)

    clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
        reg_grad_w,
        reg_grad_b,
        max_grad_norm=cfg.max_grad_norm,
    )

    updated_w = tuple(
        float(w) - lr * float(g)
        for w, g in zip(state.weights, clipped_w)
    )
    updated_b = float(state.bias) - lr * clipped_b
    delta_sq = sum(
        (nw - ow) * (nw - ow) for nw, ow in zip(updated_w, state.weights)
    ) + (updated_b - state.bias) * (updated_b - state.bias)
    delta_norm = math.sqrt(delta_sq)

    next_state = RampModelState(
        weights=updated_w,
        bias=updated_b,
        step=state.step + 1,
    )
    return RampUpdateStep(
        previous_state=state,
        new_state=next_state,
        reduced_batch=reduced,
        learning_rate=lr,
        raw_grad_norm=raw_norm,
        clipped_grad_norm=clipped_norm,
        was_clipped=was_clipped,
        weight_delta_norm=delta_norm,
        skipped_update=False,
        micro_batch_count=micro_batch_count,
    )


class MicroBatchAccumulator:
    """Stateful scheduler accumulating exact rational partials before a synchronized step."""

    def __init__(
        self,
        state: RampModelState,
        config: RampUpdateConfig | None = None,
    ) -> None:
        self._state = state
        self._config = config or RampUpdateConfig()
        self._partials: list[BankPartialAccum] = []

    @property
    def state(self) -> RampModelState:
        return self._state

    @property
    def pending_partials(self) -> int:
        return len(self._partials)

    def add_micro_batch(
        self,
        records: Sequence[ScaledCylinderRecord],
        veto_multipliers: Mapping[str, float] | None = None,
        bank_scope: str = "micro",
    ) -> BankPartialAccum:
        """Reduce one micro-batch against current pinned weights and queue its partial."""
        partial = reduce_scaled_records(
            records,
            weights=self._state.weights,
            bias=self._state.bias,
            veto_multipliers=veto_multipliers,
            bank_scope=bank_scope,
        )
        self._partials.append(partial)
        return partial

    def add_partial(self, partial: BankPartialAccum) -> None:
        """Append an externally reduced bank partial accumulator."""
        self._partials.append(partial)

    def finalize_step(self, reject_duplicate_keys: bool = False) -> RampUpdateStep:
        """Merge all queued partials, apply clipped decayed update, and reset buffer."""
        batch_count = len(self._partials)
        merged = merge_bank_partials(
            self._partials,
            reject_duplicate_keys=reject_duplicate_keys,
        )
        reduced = finalize_reduction(merged)
        step_result = apply_gradient_update(
            self._state,
            reduced=reduced,
            config=self._config,
            micro_batch_count=batch_count,
        )
        self._state = step_result.new_state
        self._partials.clear()
        return step_result


def run_micro_batch_accumulation(
    records: Sequence[ScaledCylinderRecord],
    state: RampModelState,
    micro_batch_size: int = 8,
    config: RampUpdateConfig | None = None,
    veto_multipliers: Mapping[str, float] | None = None,
    veto_policy: ThermalVetoPolicy | None = None,
) -> RampUpdateStep:
    """Slice records into micro-batches, accumulate exact gradients, and execute one step."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    active_multipliers = veto_multipliers
    if active_multipliers is None and veto_policy is not None:
        audit = arbitrate_thermal_safety(
            records,
            weights=state.weights,
            bias=state.bias,
            policy=veto_policy,
        )
        active_multipliers = build_veto_multiplier_map(audit)

    accumulator = MicroBatchAccumulator(state=state, config=config)
    for start in range(0, len(records), micro_batch_size):
        chunk = records[start : start + micro_batch_size]
        accumulator.add_micro_batch(
            chunk,
            veto_multipliers=active_multipliers,
            bank_scope=f"mb-{start // micro_batch_size}",
        )
    return accumulator.finalize_step()


def run_sharded_bank_accumulation(
    records: Sequence[ScaledCylinderRecord],
    state: RampModelState,
    config: RampUpdateConfig | None = None,
    veto_multipliers: Mapping[str, float] | None = None,
) -> RampUpdateStep:
    """Reduce records independently per bottle bank, merge partials, and apply one step."""
    merged = reduce_sharded_by_bank(
        records,
        weights=state.weights,
        bias=state.bias,
        veto_multipliers=veto_multipliers,
    )
    reduced = finalize_reduction(merged)
    bank_count = len({rec.sample.bottle_bank for rec in records}) if records else 0
    return apply_gradient_update(
        state,
        reduced=reduced,
        config=config,
        micro_batch_count=bank_count,
    )


def max_state_delta(left: RampModelState, right: RampModelState) -> float:
    """Compute maximum absolute difference across model weights and bias."""
    diffs = [abs(a - b) for a, b in zip(left.weights, right.weights)]
    diffs.append(abs(left.bias - right.bias))
    return max(diffs) if diffs else 0.0
