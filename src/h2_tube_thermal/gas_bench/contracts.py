"""Contracts for 5-mode parity verification, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParitySnapshot:
    """Captured gradient/parameter outcome for one reduction execution mode."""

    mode_name: str
    active_count: int
    mse_loss: float
    bias: float
    weights: tuple[float, ...]
    fingerprint: str


@dataclass(frozen=True)
class ParityReport:
    """Five-mode numerical parity report across batching, shuffling, and bank sharding."""

    sample_count: int
    active_count: int
    blank_count: int
    micro_batch_size: int
    modes: tuple[ModeParitySnapshot, ...]
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    all_fingerprints_match: bool
    parity_passed: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for item in payload["modes"]:
            item["weights"] = list(item["weights"])
        return payload


@dataclass(frozen=True)
class FaultReplaySummary:
    """Verification summary of lock conflicts, idempotency, retraction, and rollback."""

    optimistic_lock_rejected: bool
    idempotent_replay_preserved: bool
    idempotency_conflict_rejected: bool
    late_bank_retracted: bool
    rollback_restored_clean_weights: bool
    rollback_cleared_dirty_vetoes: bool
    rollback_cleared_checkpoints: int
    stale_epoch_request_rejected: bool = True
    rolled_back_digest_conflict_rejected: bool = True
    resubmission_re_adjudicated: bool = True
    resubmission_matches_clean_rerun: bool = True
    retraction_survives_repeated_rollback: bool = True
    all_checks_passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkSummary:
    """Streaming O(N) throughput and tracemalloc bounded-memory benchmark metrics."""

    total_items: int
    num_batches: int
    processed_active: int
    processed_blanks: int
    elapsed_ms: float
    items_per_sec: float
    early_peak_kib: float
    final_peak_kib: float
    memory_growth_ratio: float
    bounded_memory_ok: bool
    parity_report: ParityReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items, "num_batches": self.num_batches,
            "processed_active": self.processed_active, "processed_blanks": self.processed_blanks,
            "elapsed_ms": round(self.elapsed_ms, 3), "items_per_sec": round(self.items_per_sec, 1),
            "early_peak_kib": round(self.early_peak_kib, 2), "final_peak_kib": round(self.final_peak_kib, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
            "bounded_memory_ok": self.bounded_memory_ok, "parity": self.parity_report.to_dict(),
        }
