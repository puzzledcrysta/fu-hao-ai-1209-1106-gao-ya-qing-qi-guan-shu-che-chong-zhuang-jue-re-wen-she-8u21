"""Stream filtering, blank-cylinder masking, micro-batching, and bank sharding."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from h2_tube_thermal.bottle_stream.contracts import (
    CylinderFillSample,
    CylinderMicroBatch,
    StreamWindowPolicy,
    StreamWindowReport,
    TaggedCylinderSample,
)

_REQUIRED_FIELDS = (
    "trailer_id", "bottle_bank", "inlet_pressure_mpa", "ambient_temp_k",
    "pre_cool_temp_k", "ramp_rate_mpa_min", "initial_soc_pct", "target_pressure_mpa",
    "measured_temp_rise_k", "fill_mass_kg", "sample_epoch",
)


def canonical_cylinder_key(sample: CylinderFillSample) -> str:
    """Construct a deterministic sort key uniquely identifying a cylinder event."""
    return f"{sample.trailer_id.strip()}|{sample.bottle_bank.strip()}|{sample.cylinder_slot.strip()}|{int(sample.sample_epoch):012d}"


def _slot_identity_key(sample: CylinderFillSample) -> tuple[str, str, str, int]:
    return (sample.trailer_id.strip(), sample.bottle_bank.strip(), sample.cylinder_slot.strip(), int(sample.sample_epoch))


def sample_from_dict(payload: dict[str, Any]) -> CylinderFillSample:
    """Parse and validate a raw dictionary into a CylinderFillSample."""
    missing = [key for key in _REQUIRED_FIELDS if key not in payload]
    if missing:
        raise ValueError(f"Missing required cylinder fields: {', '.join(missing)}")
    trailer_id = str(payload["trailer_id"]).strip()
    bottle_bank = str(payload["bottle_bank"]).strip()
    cylinder_slot = str(payload.get("cylinder_slot") or f"{bottle_bank}-01").strip()
    if not trailer_id or not bottle_bank or not cylinder_slot:
        raise ValueError("trailer_id, bottle_bank, and cylinder_slot must be non-empty")
    return CylinderFillSample(
        trailer_id=trailer_id, bottle_bank=bottle_bank, cylinder_slot=cylinder_slot,
        inlet_pressure_mpa=float(payload["inlet_pressure_mpa"]),
        ambient_temp_k=float(payload["ambient_temp_k"]),
        pre_cool_temp_k=float(payload["pre_cool_temp_k"]),
        ramp_rate_mpa_min=float(payload["ramp_rate_mpa_min"]),
        initial_soc_pct=float(payload["initial_soc_pct"]),
        target_pressure_mpa=float(payload["target_pressure_mpa"]),
        measured_temp_rise_k=float(payload["measured_temp_rise_k"]),
        fill_mass_kg=float(payload["fill_mass_kg"]),
        is_blank_cylinder=bool(payload.get("is_blank_cylinder", False)),
        sample_epoch=int(payload["sample_epoch"]),
    )


def sample_to_dict(sample: CylinderFillSample) -> dict[str, Any]:
    """Serialize a CylinderFillSample into a JSON-compatible dictionary."""
    return {
        "trailer_id": sample.trailer_id, "bottle_bank": sample.bottle_bank,
        "cylinder_slot": sample.cylinder_slot, "inlet_pressure_mpa": sample.inlet_pressure_mpa,
        "ambient_temp_k": sample.ambient_temp_k, "pre_cool_temp_k": sample.pre_cool_temp_k,
        "ramp_rate_mpa_min": sample.ramp_rate_mpa_min, "initial_soc_pct": sample.initial_soc_pct,
        "target_pressure_mpa": sample.target_pressure_mpa, "measured_temp_rise_k": sample.measured_temp_rise_k,
        "fill_mass_kg": sample.fill_mass_kg, "is_blank_cylinder": sample.is_blank_cylinder,
        "sample_epoch": sample.sample_epoch,
    }


def _classify_cylinder_slot(sample: CylinderFillSample) -> tuple[float, str]:
    if sample.is_blank_cylinder:
        return 0.0, "blank_cylinder_slot"
    if sample.fill_mass_kg == 0.0 and sample.ramp_rate_mpa_min == 0.0:
        return 0.0, "valved_off_idle_slot"
    return 1.0, "active_cylinder"


def filter_and_tag_stream(
    samples: Iterable[CylinderFillSample],
    policy: StreamWindowPolicy | None = None,
) -> StreamWindowReport:
    """Filter out future/stale/retracted samples and tag blank cylinder slots."""
    active_policy = policy or StreamWindowPolicy()
    excluded = {bank.strip() for bank in active_policy.excluded_banks if bank.strip()}
    total_received = cutoff_dropped = stale_dropped = retracted_dropped = duplicate_dropped = 0
    seen_keys: set[tuple[str, str, str, int]] = set()
    accepted: list[TaggedCylinderSample] = []

    for sample in samples:
        total_received += 1
        if sample.bottle_bank.strip() in excluded:
            retracted_dropped += 1
            continue
        if active_policy.cutoff_epoch is not None and sample.sample_epoch > active_policy.cutoff_epoch:
            cutoff_dropped += 1
            continue
        if active_policy.min_epoch is not None and sample.sample_epoch < active_policy.min_epoch:
            stale_dropped += 1
            continue
        identity = _slot_identity_key(sample)
        if active_policy.deduplicate_slots:
            if identity in seen_keys:
                duplicate_dropped += 1
                continue
            seen_keys.add(identity)
        mask, reason = _classify_cylinder_slot(sample)
        accepted.append(TaggedCylinderSample(canonical_cylinder_key(sample), sample, mask, reason))

    accepted.sort(key=lambda item: item.canonical_key)
    bank_counts: dict[str, int] = defaultdict(int)
    active_count = blank_count = 0
    for item in accepted:
        if item.active_mask > 0.0:
            active_count += 1
            bank_counts[item.sample.bottle_bank] += 1
        else:
            blank_count += 1

    return StreamWindowReport(
        tagged_records=tuple(accepted), total_received=total_received,
        active_count=active_count, blank_count=blank_count,
        cutoff_dropped_count=cutoff_dropped, stale_dropped_count=stale_dropped,
        retracted_bank_dropped=retracted_dropped, duplicate_dropped_count=duplicate_dropped,
        bank_counts=dict(sorted(bank_counts.items())),
    )


def pad_batch_with_blank_cylinders(
    records: Sequence[TaggedCylinderSample], target_width: int,
    trailer_id: str = "PAD-TRAILER", bottle_bank: str = "blank_bank", epoch: int = 0,
) -> tuple[TaggedCylinderSample, ...]:
    """Pad a tagged sequence to a fixed width using zero-contribution blank cylinders."""
    if target_width <= 0:
        raise ValueError("target_width must be positive")
    output = list(records)
    pad_idx = 0
    while len(output) < target_width:
        pad_idx += 1
        blank = CylinderFillSample(
            trailer_id, bottle_bank, f"BLANK-{pad_idx:03d}", 0.0, 293.15, 253.15,
            0.0, 0.0, 0.0, 0.0, 0.0, True, epoch,
        )
        output.append(TaggedCylinderSample(canonical_cylinder_key(blank), blank, 0.0, "blank_cylinder_slot"))
    return tuple(output)


def build_micro_batches(
    records: Sequence[TaggedCylinderSample], micro_batch_size: int = 8,
    preserve_order: bool = False, pad_last_batch: bool = False,
) -> tuple[CylinderMicroBatch, ...]:
    """Split tagged cylinder records into deterministic micro-batches."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    ordered = list(records) if preserve_order else sorted(records, key=lambda item: item.canonical_key)
    if not ordered:
        return ()
    batches: list[CylinderMicroBatch] = []
    for idx in range(0, len(ordered), micro_batch_size):
        chunk = tuple(ordered[idx : idx + micro_batch_size])
        if pad_last_batch and len(chunk) < micro_batch_size:
            ref = chunk[0].sample
            chunk = pad_batch_with_blank_cylinders(chunk, micro_batch_size, ref.trailer_id, ref.bottle_bank, ref.sample_epoch)
        active = sum(1 for item in chunk if item.active_mask > 0.0)
        banks = sorted({item.sample.bottle_bank for item in chunk if item.active_mask > 0.0})
        scope = banks[0] if len(banks) == 1 else ("mixed" if banks else "blank_only")
        batches.append(CylinderMicroBatch(len(batches), scope, chunk, active, len(chunk) - active))
    return tuple(batches)


def partition_by_bottle_bank(
    records: Sequence[TaggedCylinderSample],
) -> dict[str, tuple[TaggedCylinderSample, ...]]:
    """Group tagged cylinder records into physically independent bottle-bank shards."""
    shards: dict[str, list[TaggedCylinderSample]] = defaultdict(list)
    for item in records:
        shards[item.sample.bottle_bank].append(item)
    return {bank: tuple(sorted(items, key=lambda elem: elem.canonical_key)) for bank, items in sorted(shards.items())}
