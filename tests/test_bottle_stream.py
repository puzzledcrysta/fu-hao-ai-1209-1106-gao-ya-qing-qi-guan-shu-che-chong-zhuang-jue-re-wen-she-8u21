"""Unit tests for bottle_stream micro-batching, blank masking, and cutoff filtering."""

from __future__ import annotations

import unittest

from h2_tube_thermal.bottle_stream.contracts import (
    CylinderFillSample,
    StreamWindowPolicy,
)
from h2_tube_thermal.bottle_stream.service import (
    build_micro_batches,
    canonical_cylinder_key,
    filter_and_tag_stream,
    pad_batch_with_blank_cylinders,
    partition_by_bottle_bank,
    sample_from_dict,
    sample_to_dict,
)


def _make_sample(
    slot: str = "A-01",
    bank: str = "bank_a",
    epoch: int = 1000,
    is_blank: bool = False,
    fill_mass: float = 3.2,
    ramp_rate: float = 2.1,
) -> CylinderFillSample:
    return CylinderFillSample(
        trailer_id="TR-H2-01",
        bottle_bank=bank,
        cylinder_slot=slot,
        inlet_pressure_mpa=30.0,
        ambient_temp_k=293.15,
        pre_cool_temp_k=248.15,
        ramp_rate_mpa_min=ramp_rate,
        initial_soc_pct=25.0,
        target_pressure_mpa=35.0,
        measured_temp_rise_k=29.5,
        fill_mass_kg=fill_mass,
        is_blank_cylinder=is_blank,
        sample_epoch=epoch,
    )


class TestBottleStream(unittest.TestCase):
    def test_blank_cylinder_zero_contribution_tagging(self) -> None:
        samples = [
            _make_sample(slot="A-01", is_blank=False),
            _make_sample(slot="A-02", is_blank=True, fill_mass=0.0, ramp_rate=0.0),
            _make_sample(slot="A-03", is_blank=False, fill_mass=0.0, ramp_rate=0.0),
        ]
        report = filter_and_tag_stream(samples)
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.blank_count, 2)
        masks = {rec.sample.cylinder_slot: rec.active_mask for rec in report.tagged_records}
        self.assertEqual(masks["A-01"], 1.0)
        self.assertEqual(masks["A-02"], 0.0)
        self.assertEqual(masks["A-03"], 0.0)

    def test_fill_window_cutoff_isolation(self) -> None:
        samples = [
            _make_sample(slot="A-01", epoch=900),
            _make_sample(slot="A-02", epoch=1000),
            _make_sample(slot="A-03", epoch=1001),
            _make_sample(slot="A-04", epoch=1500),
        ]
        policy = StreamWindowPolicy(cutoff_epoch=1000, min_epoch=950)
        report = filter_and_tag_stream(samples, policy=policy)
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.cutoff_dropped_count, 2)
        self.assertEqual(report.stale_dropped_count, 1)
        self.assertEqual(report.tagged_records[0].sample.cylinder_slot, "A-02")

    def test_micro_batch_slicing_and_blank_padding(self) -> None:
        samples = [_make_sample(slot=f"A-{idx:02d}", epoch=1000 + idx) for idx in range(5)]
        report = filter_and_tag_stream(samples)
        batches = build_micro_batches(report.tagged_records, micro_batch_size=3, pad_last_batch=True)
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0].records), 3)
        self.assertEqual(len(batches[1].records), 3)
        self.assertEqual(batches[1].active_count, 2)
        self.assertEqual(batches[1].blank_count, 1)
        padded = pad_batch_with_blank_cylinders(report.tagged_records[:2], target_width=4)
        self.assertEqual(len(padded), 4)
        self.assertEqual(sum(1 for rec in padded if rec.active_mask == 0.0), 2)

    def test_partition_by_bottle_bank_determinism(self) -> None:
        samples = [
            _make_sample(slot="B-02", bank="bank_b", epoch=1002),
            _make_sample(slot="A-02", bank="bank_a", epoch=1001),
            _make_sample(slot="A-01", bank="bank_a", epoch=1000),
            _make_sample(slot="B-01", bank="bank_b", epoch=1000),
        ]
        report = filter_and_tag_stream(samples)
        shards = partition_by_bottle_bank(report.tagged_records)
        self.assertEqual(list(shards.keys()), ["bank_a", "bank_b"])
        self.assertEqual([r.sample.cylinder_slot for r in shards["bank_a"]], ["A-01", "A-02"])
        self.assertEqual([r.sample.cylinder_slot for r in shards["bank_b"]], ["B-01", "B-02"])

    def test_duplicate_slot_and_retracted_bank_exclusion(self) -> None:
        dup = _make_sample(slot="A-01", bank="bank_a", epoch=1000)
        retracted = _make_sample(slot="C-01", bank="bank_c", epoch=1000)
        report = filter_and_tag_stream(
            [dup, dup, retracted],
            policy=StreamWindowPolicy(excluded_banks=("bank_c",)),
        )
        self.assertEqual(report.active_count, 1)
        self.assertEqual(report.duplicate_dropped_count, 1)
        self.assertEqual(report.retracted_bank_dropped, 1)

    def test_sample_dict_roundtrip_and_validation(self) -> None:
        orig = _make_sample(slot="D-09", bank="bank_d", epoch=2025)
        raw = sample_to_dict(orig)
        restored = sample_from_dict(raw)
        self.assertEqual(orig, restored)
        self.assertEqual(canonical_cylinder_key(orig), canonical_cylinder_key(restored))
        with self.assertRaises(ValueError):
            sample_from_dict({"trailer_id": "TR-1"})


if __name__ == "__main__":
    unittest.main()
