"""Data contracts for high-pressure hydrogen tube trailer filling telemetry streams."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, ...] = (
    "inlet_pressure_mpa",
    "ambient_temp_k",
    "pre_cool_temp_k",
    "ramp_rate_mpa_min",
    "initial_soc_pct",
    "target_pressure_mpa",
)

FEATURE_COUNT: int = len(FEATURE_NAMES)


@dataclass(frozen=True)
class CylinderFillSample:
    """Single cylinder filling telemetry record from a tube trailer bottle bank."""

    trailer_id: str
    bottle_bank: str
    cylinder_slot: str
    inlet_pressure_mpa: float
    ambient_temp_k: float
    pre_cool_temp_k: float
    ramp_rate_mpa_min: float
    initial_soc_pct: float
    target_pressure_mpa: float
    measured_temp_rise_k: float
    fill_mass_kg: float
    is_blank_cylinder: bool
    sample_epoch: int

    def raw_feature_tuple(self) -> tuple[float, ...]:
        """Return ordered 6-element numeric feature tuple."""
        return (
            self.inlet_pressure_mpa,
            self.ambient_temp_k,
            self.pre_cool_temp_k,
            self.ramp_rate_mpa_min,
            self.initial_soc_pct,
            self.target_pressure_mpa,
        )


@dataclass(frozen=True)
class StreamWindowPolicy:
    """Filtering and micro-batching controls for cylinder bank ingestion."""

    cutoff_epoch: int | None = None
    min_epoch: int | None = None
    micro_batch_size: int = 8
    deduplicate_slots: bool = True
    excluded_banks: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaggedCylinderSample:
    """Stream-validated cylinder sample with canonical key and mask weight."""

    canonical_key: str
    sample: CylinderFillSample
    active_mask: float
    tag_reason: str


@dataclass(frozen=True)
class CylinderMicroBatch:
    """Fixed-order micro-batch of tagged cylinder records."""

    batch_index: int
    bank_scope: str
    records: tuple[TaggedCylinderSample, ...]
    active_count: int
    blank_count: int


@dataclass(frozen=True)
class StreamWindowReport:
    """Summary of stream ingestion, cutoff filtering, blank tagging, and deduplication."""

    tagged_records: tuple[TaggedCylinderSample, ...]
    total_received: int
    active_count: int
    blank_count: int
    cutoff_dropped_count: int
    stale_dropped_count: int
    retracted_bank_dropped: int
    duplicate_dropped_count: int
    bank_counts: dict[str, int]
