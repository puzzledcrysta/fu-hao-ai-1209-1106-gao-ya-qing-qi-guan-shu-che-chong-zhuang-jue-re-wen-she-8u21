"""Robust overheating-bank outlier detection and SAE-like thermal ceiling arbitration."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from h2_tube_thermal.bottle_stream.contracts import FEATURE_COUNT
from h2_tube_thermal.gas_scale.contracts import ScaledCylinderRecord
from h2_tube_thermal.thermal_veto.contracts import (
    BankQuarantineSummary,
    BankVetoDecision,
    ThermalVetoPolicy,
    VetoAuditBatch,
)

MAD_CONSISTENCY_FACTOR: float = 1.4826


def _exact_median(values: Sequence[float]) -> float:
    """Compute exact sorted median for order-invariant robust statistics."""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _predict_temp_rise(
    features: Sequence[float],
    weights: Sequence[float],
    bias: float,
) -> float:
    """Compute linear adiabatic temperature-rise prediction."""
    total = float(bias)
    for w_val, x_val in zip(weights, features):
        total += float(w_val) * float(x_val)
    return total


def _is_physical_kelvin_baseline(ambient_temp_k: float) -> bool:
    """Identify standard Kelvin range vs synthetic shifted-offset telemetry."""
    return 150.0 <= ambient_temp_k <= 450.0


def arbitrate_thermal_safety(
    records: Sequence[ScaledCylinderRecord],
    weights: Sequence[float],
    bias: float,
    policy: ThermalVetoPolicy | None = None,
) -> VetoAuditBatch:
    """Evaluate usable cylinders for overheating ceiling breaches and residual outliers."""
    if len(weights) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} weights, received {len(weights)}")

    active_policy = policy or ThermalVetoPolicy()
    ordered = sorted(records, key=lambda rec: rec.canonical_key)
    usable = [rec for rec in ordered if rec.is_usable and rec.effective_weight > 0.0]

    if not usable:
        return VetoAuditBatch(
            decisions=(),
            multipliers={},
            quarantined_banks=(),
            median_residual_k=0.0,
            robust_scale_k=active_policy.mad_floor_k,
            accepted_count=0,
            downweighted_count=0,
            vetoed_count=0,
        )

    predictions: dict[str, float] = {}
    residuals: dict[str, float] = {}
    for rec in usable:
        pred = _predict_temp_rise(rec.features, weights, bias)
        predictions[rec.canonical_key] = pred
        residuals[rec.canonical_key] = rec.target_temp_rise_k - pred

    res_values = [residuals[rec.canonical_key] for rec in usable]
    median_res = _exact_median(res_values)
    abs_devs = [abs(val - median_res) for val in res_values]
    mad_val = _exact_median(abs_devs)
    robust_scale = max(active_policy.mad_floor_k, MAD_CONSISTENCY_FACTOR * mad_val)

    decisions: list[BankVetoDecision] = []
    multipliers: dict[str, float] = {}
    accepted_count = 0
    downweighted_count = 0
    vetoed_count = 0

    bank_buckets: dict[tuple[str, str], list[BankVetoDecision]] = defaultdict(list)

    for rec in usable:
        sample = rec.sample
        pred = predictions[rec.canonical_key]
        res = residuals[rec.canonical_key]
        z_score = abs(res - median_res) / robust_scale if math.isfinite(res) else float("inf")

        physical_ambient = _is_physical_kelvin_baseline(sample.ambient_temp_k)
        peak_temp_k = (
            sample.ambient_temp_k + sample.measured_temp_rise_k
            if physical_ambient
            else 293.15 + sample.measured_temp_rise_k
        )
        ceiling_breach = physical_ambient and (peak_temp_k > active_policy.max_temp_ceiling_k)
        rise_breach = sample.measured_temp_rise_k > active_policy.max_temp_rise_k

        if ceiling_breach:
            decision_state = "vetoed"
            mult = 0.0
            reason = f"liner_ceiling_breach_{peak_temp_k:.2f}K"
            vetoed_count += 1
        elif rise_breach:
            decision_state = "vetoed"
            mult = 0.0
            reason = f"temp_rise_breach_{sample.measured_temp_rise_k:.2f}K"
            vetoed_count += 1
        elif z_score >= active_policy.hard_veto_z:
            decision_state = "vetoed"
            mult = 0.0
            reason = f"residual_outlier_z_{z_score:.2f}"
            vetoed_count += 1
        elif z_score >= active_policy.downweight_z:
            decision_state = "downweighted"
            raw_mult = active_policy.downweight_z / z_score
            mult = max(active_policy.min_downweight, min(0.999999, raw_mult))
            reason = f"thermal_excursion_downweight_z_{z_score:.2f}"
            downweighted_count += 1
        else:
            decision_state = "accepted"
            mult = 1.0
            reason = "within_safety_envelope"
            accepted_count += 1

        entry = BankVetoDecision(
            canonical_key=rec.canonical_key,
            trailer_id=sample.trailer_id,
            bottle_bank=sample.bottle_bank,
            decision=decision_state,
            weight_multiplier=mult,
            predicted_rise_k=pred,
            measured_rise_k=sample.measured_temp_rise_k,
            peak_temp_k=peak_temp_k,
            residual_k=res,
            residual_z=z_score,
            reason=reason,
        )
        decisions.append(entry)
        multipliers[rec.canonical_key] = mult
        bank_buckets[(sample.trailer_id, sample.bottle_bank)].append(entry)

    quarantined: list[BankQuarantineSummary] = []
    for (trailer_id, bottle_bank), bank_items in sorted(bank_buckets.items()):
        total_in_bank = len(bank_items)
        vetoed_in_bank = [item for item in bank_items if item.decision == "vetoed"]
        down_in_bank = [item for item in bank_items if item.decision == "downweighted"]
        if not vetoed_in_bank:
            continue

        veto_ratio = len(vetoed_in_bank) / total_in_bank
        peak_bank_temp = max(item.peak_temp_k for item in vetoed_in_bank)
        max_z = max(item.residual_z for item in vetoed_in_bank)
        top_reason = sorted(vetoed_in_bank, key=lambda x: (-x.peak_temp_k, -x.residual_z))[0].reason

        if veto_ratio >= active_policy.bank_quarantine_ratio or peak_bank_temp > active_policy.max_temp_ceiling_k:
            quarantined.append(
                BankQuarantineSummary(
                    trailer_id=trailer_id,
                    bottle_bank=bottle_bank,
                    total_active_cylinders=total_in_bank,
                    vetoed_cylinders=len(vetoed_in_bank),
                    downweighted_cylinders=len(down_in_bank),
                    peak_temp_k=peak_bank_temp,
                    max_residual_z=max_z,
                    reason=top_reason,
                )
            )
            if veto_ratio >= active_policy.bank_quarantine_ratio:
                for item in bank_items:
                    multipliers[item.canonical_key] = 0.0

    return VetoAuditBatch(
        decisions=tuple(decisions),
        multipliers=multipliers,
        quarantined_banks=tuple(quarantined),
        median_residual_k=median_res,
        robust_scale_k=robust_scale,
        accepted_count=accepted_count,
        downweighted_count=downweighted_count,
        vetoed_count=vetoed_count,
    )


def build_veto_multiplier_map(audit: VetoAuditBatch) -> dict[str, float]:
    """Return a clean copy of the canonical-key weight multiplier mapping."""
    return dict(audit.multipliers)


def extract_quarantine_payloads(audit: VetoAuditBatch) -> tuple[dict[str, Any], ...]:
    """Convert BankQuarantineSummary objects into persistence-ready dictionaries."""
    return tuple(
        {
            "trailer_id": item.trailer_id,
            "bottle_bank": item.bottle_bank,
            "reason": item.reason,
            "peak_temp_k": item.peak_temp_k,
            "residual_z": item.max_residual_z,
        }
        for item in audit.quarantined_banks
    )
