"""Reconciliation contracts for pre/post-fill alignment and anomalous batch holds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ReconcilePolicy:
    """Guardrails deciding whether a trailer fill update commits or enters hold."""

    max_parity_diff: float = 1e-10
    max_weight_delta_norm: float = 3.5
    max_loss_ceiling: float = 400.0
    max_veto_ratio: float = 0.6


@dataclass(frozen=True)
class ReconcileReport:
    """Pre/post-fill numerical alignment and temperature-rise deviation telemetry."""

    batch_id: str
    curve_version: int
    status: str
    parity_diff: float
    weight_delta_norm: float
    loss_before: float
    loss_after: float
    mae_before_k: float
    mae_after_k: float
    mean_pred_rise_k: float
    mean_measured_rise_k: float
    active_cylinders: int
    blank_cylinders: int
    cutoff_dropped: int
    sensor_fault_count: int
    vetoed_cylinders: int
    downweighted_cylinders: int
    veto_ratio: float
    quarantined_banks: tuple[str, ...]
    hold_reasons: tuple[str, ...]


@dataclass(frozen=True)
class FillCommitOutcome:
    """End-to-end outcome of committing or holding a hydrogen trailer filling batch."""

    batch_id: str
    status: str
    was_idempotent_replay: bool
    curve_version: int
    state_version: int
    step: int
    weights: tuple[float, ...]
    bias: float
    reconcile: ReconcileReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome into a JSON-ready dictionary."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["reconcile"]["quarantined_banks"] = list(self.reconcile.quarantined_banks)
        data["reconcile"]["hold_reasons"] = list(self.reconcile.hold_reasons)
        return data


@dataclass(frozen=True)
class RetractionOutcome:
    """Result of retracting a late or defective bottle bank and republishing state."""

    batch_id: str
    retracted_bank: str
    new_state_version: int
    remaining_active_cylinders: int
    weights: tuple[float, ...]
    bias: float
    recomputed_loss: float
