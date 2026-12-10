"""Data contracts for overheating cylinder bank arbitration and thermal ceiling veto."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThermalVetoPolicy:
    """Safety thresholds for SAE-style composite liner ceiling and robust outlier veto."""

    max_temp_ceiling_k: float = 358.15
    max_temp_rise_k: float = 65.0
    downweight_z: float = 2.8
    hard_veto_z: float = 5.5
    mad_floor_k: float = 0.75
    min_downweight: float = 0.15
    bank_quarantine_ratio: float = 0.5


@dataclass(frozen=True)
class BankVetoDecision:
    """Per-cylinder thermal arbitration decision with multiplier and diagnostics."""

    canonical_key: str
    trailer_id: str
    bottle_bank: str
    decision: str
    weight_multiplier: float
    predicted_rise_k: float
    measured_rise_k: float
    peak_temp_k: float
    residual_k: float
    residual_z: float
    reason: str


@dataclass(frozen=True)
class BankQuarantineSummary:
    """Aggregated quarantine alert for a bottle bank breaching thermal safety bounds."""

    trailer_id: str
    bottle_bank: str
    total_active_cylinders: int
    vetoed_cylinders: int
    downweighted_cylinders: int
    peak_temp_k: float
    max_residual_z: float
    reason: str


@dataclass(frozen=True)
class VetoAuditBatch:
    """Order-invariant batch thermal safety arbitration output."""

    decisions: tuple[BankVetoDecision, ...]
    multipliers: dict[str, float]
    quarantined_banks: tuple[BankQuarantineSummary, ...]
    median_residual_k: float
    robust_scale_k: float
    accepted_count: int
    downweighted_count: int
    vetoed_count: int
