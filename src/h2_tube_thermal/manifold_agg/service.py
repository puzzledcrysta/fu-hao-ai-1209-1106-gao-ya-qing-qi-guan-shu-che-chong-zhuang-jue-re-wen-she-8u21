"""Deterministic canonical-key exact-precision multi-bank gradient reducer."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from h2_tube_thermal.bottle_stream.contracts import FEATURE_COUNT
from h2_tube_thermal.gas_scale.contracts import ScaledCylinderRecord
from h2_tube_thermal.manifold_agg.contracts import BankPartialAccum, ReducedGradientBatch


def empty_partial(bank_scope: str = "empty", feature_dim: int = FEATURE_COUNT) -> BankPartialAccum:
    """Create an identity element for exact partial reduction monoid."""
    z = Fraction(0)
    return BankPartialAccum(bank_scope, feature_dim, 0, 0, 0, z, tuple(z for _ in range(feature_dim)), z, z, z, z, z, ())


def reduce_scaled_records(
    records: Sequence[ScaledCylinderRecord],
    weights: Sequence[float],
    bias: float,
    veto_multipliers: Mapping[str, float] | None = None,
    bank_scope: str = "all",
) -> BankPartialAccum:
    """Reduce scaled cylinder records into an exact dyadic-rational BankPartialAccum."""
    dim = len(weights)
    if dim != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} weights, received {dim}")

    weights_q = tuple(Fraction(float(w)) for w in weights)
    bias_q = Fraction(float(bias))
    zero = Fraction(0)
    grad_w = [zero for _ in range(dim)]
    grad_b = sq_error = abs_error = pred_sum = target_sum = weight_sum = zero
    active_count = skipped_count = vetoed_count = 0
    used_keys: list[str] = []

    for rec in sorted(records, key=lambda item: item.canonical_key):
        if not rec.is_usable or rec.effective_weight <= 0.0:
            skipped_count += 1
            continue
        mult = float(veto_multipliers.get(rec.canonical_key, 1.0)) if veto_multipliers is not None else 1.0
        if mult <= 0.0:
            vetoed_count += 1
            continue
        sample_w = Fraction(float(rec.effective_weight)) * Fraction(mult)
        if sample_w <= 0:
            vetoed_count += 1
            continue
        feat_q = tuple(Fraction(float(v)) for v in rec.features)
        pred_q = bias_q + sum((weights_q[i] * feat_q[i] for i in range(dim)), zero)
        target_q = Fraction(float(rec.target_temp_rise_k))
        err_q = pred_q - target_q
        for idx in range(dim):
            grad_w[idx] += sample_w * err_q * feat_q[idx]
        grad_b += sample_w * err_q
        sq_error += sample_w * err_q * err_q
        abs_error += sample_w * abs(err_q)
        pred_sum += sample_w * pred_q
        target_sum += sample_w * target_q
        weight_sum += sample_w
        active_count += 1
        used_keys.append(rec.canonical_key)

    return BankPartialAccum(
        bank_scope, dim, active_count, skipped_count, vetoed_count, weight_sum,
        tuple(grad_w), grad_b, sq_error, abs_error, pred_sum, target_sum, tuple(used_keys),
    )


def merge_bank_partials(
    partials: Sequence[BankPartialAccum],
    reject_duplicate_keys: bool = False,
) -> BankPartialAccum:
    """Associatively merge multiple BankPartialAccum shards into one exact accumulator."""
    if not partials:
        return empty_partial()
    dim = partials[0].feature_dim
    zero = Fraction(0)
    grad_w = [zero for _ in range(dim)]
    grad_b = sq_error = abs_error = pred_sum = target_sum = weight_sum = zero
    active_count = skipped_count = vetoed_count = 0
    all_keys: list[str] = []
    seen: set[str] = set()

    for part in partials:
        if part.feature_dim != dim:
            raise ValueError(f"Mismatched feature_dim: {part.feature_dim} != {dim}")
        for key in part.canonical_keys:
            if reject_duplicate_keys and key in seen:
                raise ValueError(f"Duplicate cylinder key detected across shards: {key}")
            seen.add(key)
            all_keys.append(key)
        active_count += part.active_count
        skipped_count += part.blank_or_skipped_count
        vetoed_count += part.vetoed_count
        weight_sum += part.weight_sum_q
        for idx in range(dim):
            grad_w[idx] += part.grad_w_q[idx]
        grad_b += part.grad_b_q
        sq_error += part.sq_error_q
        abs_error += part.abs_error_q
        pred_sum += part.pred_sum_q
        target_sum += part.target_sum_q

    all_keys.sort()
    scopes = sorted({p.bank_scope for p in partials if p.bank_scope})
    merged_scope = scopes[0] if len(scopes) == 1 else "merged_banks"
    return BankPartialAccum(
        merged_scope, dim, active_count, skipped_count, vetoed_count, weight_sum,
        tuple(grad_w), grad_b, sq_error, abs_error, pred_sum, target_sum, tuple(all_keys),
    )


def reduce_sharded_by_bank(
    records: Sequence[ScaledCylinderRecord],
    weights: Sequence[float],
    bias: float,
    veto_multipliers: Mapping[str, float] | None = None,
) -> BankPartialAccum:
    """Partition scaled records by bottle bank, reduce each bank independently, and merge."""
    by_bank: dict[str, list[ScaledCylinderRecord]] = defaultdict(list)
    for rec in records:
        by_bank[rec.sample.bottle_bank].append(rec)
    partials = [
        reduce_scaled_records(bank_recs, weights, bias, veto_multipliers, bank)
        for bank, bank_recs in sorted(by_bank.items())
    ]
    return merge_bank_partials(partials, reject_duplicate_keys=True)


def finalize_reduction(partial: BankPartialAccum) -> ReducedGradientBatch:
    """Convert an exact rational partial accumulator into normalized float gradients."""
    fingerprint = hashlib.sha256("\n".join(sorted(partial.canonical_keys)).encode("utf-8")).hexdigest()[:16]
    if partial.active_count == 0 or partial.weight_sum_q <= 0:
        return ReducedGradientBatch(
            0, partial.blank_or_skipped_count, partial.vetoed_count, 0.0,
            tuple(0.0 for _ in range(partial.feature_dim)), 0.0, 0.0, 0.0, 0.0, 0.0, fingerprint,
        )
    denom = partial.weight_sum_q
    return ReducedGradientBatch(
        active_count=partial.active_count,
        blank_or_skipped_count=partial.blank_or_skipped_count,
        vetoed_count=partial.vetoed_count,
        total_weight=float(denom),
        grad_weights=tuple(float(g / denom) for g in partial.grad_w_q),
        grad_bias=float(partial.grad_b_q / denom),
        mse_loss=float(partial.sq_error_q / denom),
        mae_temp_k=float(partial.abs_error_q / denom),
        mean_pred_rise_k=float(partial.pred_sum_q / denom),
        mean_measured_rise_k=float(partial.target_sum_q / denom),
        canonical_fingerprint=fingerprint,
    )


def max_reduction_delta(left: ReducedGradientBatch, right: ReducedGradientBatch) -> float:
    """Compute maximum absolute numerical difference across gradients and losses."""
    diffs = [abs(a - b) for a, b in zip(left.grad_weights, right.grad_weights)]
    diffs.extend([
        abs(left.grad_bias - right.grad_bias),
        abs(left.mse_loss - right.mse_loss),
        abs(left.mae_temp_k - right.mae_temp_k),
        abs(left.total_weight - right.total_weight),
    ])
    return max(diffs) if diffs else 0.0


def _q_to_pair(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def _pair_to_q(pair: Sequence[int]) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))


def partial_to_canonical_dict(partial: BankPartialAccum) -> dict[str, Any]:
    """Serialize BankPartialAccum losslessly using exact rational numerator/denominator pairs."""
    return {
        "bank_scope": partial.bank_scope, "feature_dim": partial.feature_dim,
        "active_count": partial.active_count, "blank_or_skipped_count": partial.blank_or_skipped_count,
        "vetoed_count": partial.vetoed_count, "weight_sum_q": _q_to_pair(partial.weight_sum_q),
        "grad_w_q": [_q_to_pair(val) for val in partial.grad_w_q],
        "grad_b_q": _q_to_pair(partial.grad_b_q), "sq_error_q": _q_to_pair(partial.sq_error_q),
        "abs_error_q": _q_to_pair(partial.abs_error_q), "pred_sum_q": _q_to_pair(partial.pred_sum_q),
        "target_sum_q": _q_to_pair(partial.target_sum_q), "canonical_keys": list(partial.canonical_keys),
    }


def partial_from_canonical_dict(payload: Mapping[str, Any]) -> BankPartialAccum:
    """Deserialize an exact BankPartialAccum from canonical dictionary form."""
    return BankPartialAccum(
        str(payload["bank_scope"]), int(payload["feature_dim"]), int(payload["active_count"]),
        int(payload["blank_or_skipped_count"]), int(payload["vetoed_count"]),
        _pair_to_q(payload["weight_sum_q"]), tuple(_pair_to_q(pair) for pair in payload["grad_w_q"]),
        _pair_to_q(payload["grad_b_q"]), _pair_to_q(payload["sq_error_q"]),
        _pair_to_q(payload["abs_error_q"]), _pair_to_q(payload["pred_sum_q"]),
        _pair_to_q(payload["target_sum_q"]), tuple(str(k) for k in payload["canonical_keys"]),
    )
