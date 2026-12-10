"""Shift-invariant Kelvin scaling, thermistor sentinel isolation, and zero-variance guards."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction

from h2_tube_thermal.bottle_stream.contracts import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    CylinderFillSample,
    TaggedCylinderSample,
)
from h2_tube_thermal.gas_scale.contracts import (
    THERMISTOR_SENTINELS,
    ScaleBatchReport,
    ScaledCylinderRecord,
    ScaleProfile,
)
from h2_tube_thermal.trailer_db.contracts import FillCurveVersion
from h2_tube_thermal.trailer_db.service import TrailerDbStore

DEFAULT_ZERO_VAR_EPS: float = 1e-12


def detect_sensor_fault(sample: CylinderFillSample) -> str | None:
    """Inspect a cylinder record for broken thermistor sentinels or impossible physics."""
    checks = (
        ("inlet_pressure_mpa", sample.inlet_pressure_mpa),
        ("ambient_temp_k", sample.ambient_temp_k),
        ("pre_cool_temp_k", sample.pre_cool_temp_k),
        ("ramp_rate_mpa_min", sample.ramp_rate_mpa_min),
        ("initial_soc_pct", sample.initial_soc_pct),
        ("target_pressure_mpa", sample.target_pressure_mpa),
        ("measured_temp_rise_k", sample.measured_temp_rise_k),
        ("fill_mass_kg", sample.fill_mass_kg),
    )
    for field_name, val in checks:
        if not math.isfinite(val):
            return f"non_finite_{field_name}"
        if val in THERMISTOR_SENTINELS:
            return f"thermistor_sentinel_{field_name}"
    if sample.ambient_temp_k <= 0.0:
        return "invalid_ambient_kelvin"
    if sample.pre_cool_temp_k <= 0.0:
        return "invalid_precool_kelvin"
    if sample.inlet_pressure_mpa < 0.0 or sample.target_pressure_mpa < 0.0:
        return "negative_pressure_mpa"
    if sample.ramp_rate_mpa_min < 0.0:
        return "negative_ramp_rate"
    if sample.initial_soc_pct < 0.0 or sample.initial_soc_pct > 100.0:
        return "soc_out_of_bounds"
    if sample.fill_mass_kg < 0.0:
        return "negative_fill_mass"
    return None


def _compute_anchor_centered_stats(
    values: Sequence[float],
    zero_var_eps: float,
) -> tuple[float, float, float, float, bool]:
    """Compute shift-invariant (anchor, shifted_mean, mean, std, is_zero_var)."""
    if not values:
        return 0.0, 0.0, 0.0, 1.0, True
    anchor = float(values[0])
    count = len(values)
    deltas = [Fraction(float(v) - anchor) for v in values]
    shifted_mean_q = sum(deltas, Fraction(0)) / count
    variance_q = sum((d - shifted_mean_q) * (d - shifted_mean_q) for d in deltas) / count
    shifted_mean = float(shifted_mean_q)
    mean = float(Fraction(anchor) + shifted_mean_q)
    variance = float(variance_q)
    if variance <= 0.0:
        return anchor, shifted_mean, mean, 1.0, True
    std = math.sqrt(variance)
    if not math.isfinite(std) or std <= zero_var_eps:
        return anchor, shifted_mean, mean, 1.0, True
    return anchor, shifted_mean, mean, std, False


def load_curve_scale_profile(
    store: TrailerDbStore,
    curve_version: int | None = None,
    zero_var_eps: float = DEFAULT_ZERO_VAR_EPS,
) -> ScaleProfile:
    """Build a ScaleProfile pinned to an active or explicit curve version from trailer_db."""
    curve: FillCurveVersion = (
        store.get_curve_version(curve_version) if curve_version is not None else store.get_active_curve()
    )
    if len(curve.feature_means) != FEATURE_COUNT or len(curve.feature_stds) != FEATURE_COUNT:
        raise ValueError(f"Curve version {curve.curve_version} feature stats must have length {FEATURE_COUNT}")
    means = tuple(float(v) for v in curve.feature_means)
    safe_stds: list[float] = []
    zero_mask: list[bool] = []
    for raw_std in curve.feature_stds:
        val = float(raw_std)
        if not math.isfinite(val) or val <= zero_var_eps:
            safe_stds.append(1.0)
            zero_mask.append(True)
        else:
            safe_stds.append(val)
            zero_mask.append(False)
    return ScaleProfile(
        curve_version=curve.curve_version, curve_name=curve.curve_name, anchors=means,
        shifted_means=(0.0,) * FEATURE_COUNT, means=means, stds=tuple(safe_stds),
        zero_var_mask=tuple(zero_mask), active_sample_count=0,
        max_temp_ceiling_k=curve.max_temp_ceiling_k, max_temp_rise_k=curve.max_temp_rise_k,
    )


def fit_shift_invariant_profile(
    records: Sequence[TaggedCylinderSample], curve_version: int = 1,
    curve_name: str = "fitted-shift-invariant", max_temp_ceiling_k: float = 358.15,
    max_temp_rise_k: float = 65.0, zero_var_eps: float = DEFAULT_ZERO_VAR_EPS,
) -> ScaleProfile:
    """Fit a shift-invariant ScaleProfile exclusively from valid active cylinders."""
    ordered = sorted(records, key=lambda item: item.canonical_key)
    valid_vectors = [
        item.sample.raw_feature_tuple()
        for item in ordered
        if item.active_mask > 0.0 and not item.sample.is_blank_cylinder and detect_sensor_fault(item.sample) is None
    ]
    anchors, shifted_means, means, stds, zero_mask = [], [], [], [], []
    for dim in range(FEATURE_COUNT):
        anc, s_mean, mean, std, is_zv = _compute_anchor_centered_stats([v[dim] for v in valid_vectors], zero_var_eps)
        anchors.append(anc)
        shifted_means.append(s_mean)
        means.append(mean)
        stds.append(std)
        zero_mask.append(is_zv)
    return ScaleProfile(
        curve_version, curve_name, tuple(anchors), tuple(shifted_means), tuple(means),
        tuple(stds), tuple(zero_mask), len(valid_vectors), max_temp_ceiling_k, max_temp_rise_k,
    )


def _scale_feature_vector(raw_features: tuple[float, ...], profile: ScaleProfile) -> tuple[float, ...]:
    scaled: list[float] = []
    for dim in range(FEATURE_COUNT):
        if profile.zero_var_mask[dim]:
            scaled.append(0.0)
            continue
        z_val = ((raw_features[dim] - profile.anchors[dim]) - profile.shifted_means[dim]) / profile.stds[dim]
        scaled.append(z_val if math.isfinite(z_val) else 0.0)
    return tuple(scaled)


def scale_cylinder_records(records: Sequence[TaggedCylinderSample], profile: ScaleProfile) -> ScaleBatchReport:
    """Scale tagged cylinder records while strictly zeroing blanks and faulty thermistors."""
    scaled_records: list[ScaledCylinderRecord] = []
    fault_breakdown: dict[str, int] = defaultdict(int)
    usable_count = blank_count = sensor_fault_count = 0
    zero_vec = (0.0,) * FEATURE_COUNT

    for item in records:
        if item.active_mask <= 0.0 or item.sample.is_blank_cylinder:
            blank_count += 1
            scaled_records.append(ScaledCylinderRecord(item.canonical_key, item.sample, zero_vec, 0.0, 0.0, False, item.tag_reason))
            continue
        fault = detect_sensor_fault(item.sample)
        if fault is not None:
            sensor_fault_count += 1
            fault_breakdown[fault] += 1
            scaled_records.append(ScaledCylinderRecord(item.canonical_key, item.sample, zero_vec, 0.0, 0.0, False, fault))
            continue
        usable_count += 1
        mass_weight = max(0.25, min(4.0, item.sample.fill_mass_kg / 4.0)) if item.sample.fill_mass_kg > 0.0 else 1.0
        scaled_vec = _scale_feature_vector(item.sample.raw_feature_tuple(), profile)
        scaled_records.append(
            ScaledCylinderRecord(item.canonical_key, item.sample, scaled_vec, item.sample.measured_temp_rise_k, float(item.active_mask * mass_weight), True, "usable")
        )

    zero_var_names = tuple(FEATURE_NAMES[idx] for idx, is_zv in enumerate(profile.zero_var_mask) if is_zv)
    return ScaleBatchReport(
        profile, tuple(scaled_records), usable_count, blank_count,
        sensor_fault_count, zero_var_names, dict(sorted(fault_breakdown.items())),
    )
