"""Persistence contracts and exceptions for SQLite WAL tube-trailer state."""

from __future__ import annotations

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a commit's expected_version does not match active state."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a batch_id is reused with a different payload digest."""


@dataclass(frozen=True)
class FillCurveVersion:
    """Versioned hydrogen filling curve and feature normalization baseline."""

    curve_version: int
    curve_name: str
    max_temp_ceiling_k: float
    max_temp_rise_k: float
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    is_active: bool
    created_at: str


@dataclass(frozen=True)
class ThermalCheckpoint:
    """Versioned model weights and step state for adiabatic temperature-rise modeling."""

    checkpoint_id: int
    curve_version: int
    state_version: int
    step: int
    weights: tuple[float, ...]
    bias: float
    last_loss: float
    batch_id: str
    is_active: bool
    created_at: str


@dataclass(frozen=True)
class CommitLogEntry:
    """Audit and idempotency record for each trailer filling micro-batch commit."""

    batch_id: str
    curve_version: int
    state_version: int
    payload_digest: str
    status: str
    active_cylinders: int
    blank_cylinders: int
    vetoed_count: int
    reconcile_diff: float
    retracted_bank: str
    response_json: str
    created_at: str


@dataclass(frozen=True)
class VetoedBankRecord:
    """Quarantined bottle bank flagged for thermal ceiling breach or residual outlier."""

    veto_id: int
    curve_version: int
    state_version: int
    batch_id: str
    trailer_id: str
    bottle_bank: str
    reason: str
    peak_temp_k: float
    residual_z: float
    is_active: bool
    created_at: str


@dataclass(frozen=True)
class RollbackResult:
    """Outcome summary after rolling back to a historical curve or state version."""

    target_curve_version: int
    restored_state_version: int
    restored_step: int
    restored_weights: tuple[float, ...]
    restored_bias: float
    deactivated_checkpoints: int
    deactivated_commits: int
    cleared_vetoed_banks: int
