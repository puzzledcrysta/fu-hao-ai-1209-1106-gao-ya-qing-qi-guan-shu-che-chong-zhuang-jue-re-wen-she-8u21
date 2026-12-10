"""Contracts for shift-invariant hydrogen filling feature normalization."""

from __future__ import annotations

from dataclasses import dataclass

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample

THERMISTOR_SENTINELS: frozenset[float] = frozenset(
    {-32768.0, -9999.0, -999.0, 9999.0, 32767.0, 99999.0}
)


@dataclass(frozen=True)
class ScaleProfile:
    """Shift-invariant feature scaling parameters pinned to a filling curve version."""

    curve_version: int
    curve_name: str
    anchors: tuple[float, ...]
    shifted_means: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_var_mask: tuple[bool, ...]
    active_sample_count: int
    max_temp_ceiling_k: float
    max_temp_rise_k: float


@dataclass(frozen=True)
class ScaledCylinderRecord:
    """Normalized cylinder feature vector with explicit usability and fault metadata."""

    canonical_key: str
    sample: CylinderFillSample
    features: tuple[float, ...]
    target_temp_rise_k: float
    effective_weight: float
    is_usable: bool
    isolation_reason: str


@dataclass(frozen=True)
class ScaleBatchReport:
    """Normalization report covering usable cylinders, blank slots, and isolated sensors."""

    profile: ScaleProfile
    records: tuple[ScaledCylinderRecord, ...]
    usable_count: int
    blank_count: int
    sensor_fault_count: int
    zero_var_features: tuple[str, ...]
    fault_breakdown: dict[str, int]
