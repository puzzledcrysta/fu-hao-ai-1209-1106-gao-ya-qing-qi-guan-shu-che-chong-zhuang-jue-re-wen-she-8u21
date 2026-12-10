"""Unit tests for manifold_agg deterministic exact-precision multi-bank reduction."""

from __future__ import annotations

import random
import unittest

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample
from h2_tube_thermal.bottle_stream.service import filter_and_tag_stream
from h2_tube_thermal.gas_scale.service import (
    fit_shift_invariant_profile,
    scale_cylinder_records,
)
from h2_tube_thermal.manifold_agg.service import (
    empty_partial,
    finalize_reduction,
    max_reduction_delta,
    merge_bank_partials,
    partial_from_canonical_dict,
    partial_to_canonical_dict,
    reduce_scaled_records,
    reduce_sharded_by_bank,
)


def _scaled_fixture(count: int = 36, seed: int = 42):
    rng = random.Random(seed)
    banks = ("bank_a", "bank_b", "bank_c", "bank_d")
    samples = []
    for idx in range(count):
        is_blank = (idx % 7 == 0)
        samples.append(
            CylinderFillSample(
                trailer_id="TR-H2-20",
                bottle_bank=banks[idx % 4],
                cylinder_slot=f"C-{idx:03d}",
                inlet_pressure_mpa=0.0 if is_blank else rng.uniform(22.0, 38.0),
                ambient_temp_k=rng.uniform(280.0, 305.0),
                pre_cool_temp_k=rng.uniform(238.0, 258.0),
                ramp_rate_mpa_min=0.0 if is_blank else rng.uniform(1.0, 4.2),
                initial_soc_pct=0.0 if is_blank else rng.uniform(10.0, 65.0),
                target_pressure_mpa=0.0 if is_blank else rng.choice((25.0, 35.0, 45.0)),
                measured_temp_rise_k=0.0 if is_blank else rng.uniform(16.0, 44.0),
                fill_mass_kg=0.0 if is_blank else rng.uniform(2.0, 5.2),
                is_blank_cylinder=is_blank,
                sample_epoch=8000 + idx * 5,
            )
        )
    tagged = filter_and_tag_stream(samples).tagged_records
    profile = fit_shift_invariant_profile(tagged)
    return scale_cylinder_records(tagged, profile).records


class TestManifoldAgg(unittest.TestCase):
    def test_five_mode_reduction_parity(self) -> None:
        records = _scaled_fixture(count=48, seed=101)
        weights = (1.2, 0.35, -0.7, 2.1, -1.3, 1.5)
        bias = 26.5

        single = finalize_reduction(
            merge_bank_partials(
                [reduce_scaled_records([rec], weights, bias, bank_scope="single") for rec in records]
            )
        )
        micro = finalize_reduction(
            merge_bank_partials(
                [
                    reduce_scaled_records(records[i : i + 5], weights, bias, bank_scope=f"mb-{i}")
                    for i in range(0, len(records), 5)
                ]
            )
        )
        full = finalize_reduction(reduce_scaled_records(records, weights, bias, bank_scope="full"))

        shuffled = list(records)
        random.Random(999).shuffle(shuffled)
        shuf_red = finalize_reduction(
            merge_bank_partials(
                [
                    reduce_scaled_records(shuffled[i : i + 7], weights, bias, bank_scope=f"sh-{i}")
                    for i in range(0, len(shuffled), 7)
                ]
            )
        )
        sharded = finalize_reduction(reduce_sharded_by_bank(shuffled, weights, bias))

        for candidate in (micro, full, shuf_red, sharded):
            self.assertEqual(max_reduction_delta(single, candidate), 0.0)
            self.assertEqual(single.canonical_fingerprint, candidate.canonical_fingerprint)

    def test_blank_and_faulty_slots_zero_gradient_impact(self) -> None:
        records = _scaled_fixture(count=28, seed=102)
        active_only = tuple(rec for rec in records if rec.is_usable)
        weights = (1.0, 0.2, -0.4, 1.5, -0.8, 1.1)
        bias = 25.0

        red_with_blanks = finalize_reduction(reduce_scaled_records(records, weights, bias))
        red_active_only = finalize_reduction(reduce_scaled_records(active_only, weights, bias))
        self.assertEqual(max_reduction_delta(red_with_blanks, red_active_only), 0.0)
        self.assertGreater(red_with_blanks.blank_or_skipped_count, 0)

    def test_bank_partial_serialization_lossless_merge(self) -> None:
        records = _scaled_fixture(count=24, seed=103)
        weights = (0.9, 0.3, -0.5, 1.8, -1.0, 1.2)
        bias = 24.0

        p1 = reduce_scaled_records(records[:12], weights, bias, bank_scope="shard_1")
        p2 = reduce_scaled_records(records[12:], weights, bias, bank_scope="shard_2")
        r1 = partial_from_canonical_dict(partial_to_canonical_dict(p1))
        r2 = partial_from_canonical_dict(partial_to_canonical_dict(p2))

        merged = finalize_reduction(merge_bank_partials([r2, r1], reject_duplicate_keys=True))
        full = finalize_reduction(reduce_scaled_records(records, weights, bias))
        self.assertEqual(max_reduction_delta(merged, full), 0.0)

    def test_duplicate_key_detection_across_shards(self) -> None:
        records = _scaled_fixture(count=10, seed=104)
        weights = (1.0, 0.0, 0.0, 1.0, 0.0, 1.0)
        p1 = reduce_scaled_records(records[:6], weights, 20.0)
        p2 = reduce_scaled_records(records[4:], weights, 20.0)
        with self.assertRaises(ValueError):
            merge_bank_partials([p1, p2], reject_duplicate_keys=True)

    def test_empty_and_all_vetoed_reduction_identity(self) -> None:
        records = _scaled_fixture(count=8, seed=105)
        weights = (1.0, 0.0, 0.0, 1.0, 0.0, 1.0)
        zero_mults = {rec.canonical_key: 0.0 for rec in records}
        vetoed = finalize_reduction(reduce_scaled_records(records, weights, 20.0, veto_multipliers=zero_mults))
        empty = finalize_reduction(empty_partial())
        self.assertEqual(vetoed.active_count, 0)
        self.assertEqual(vetoed.grad_weights, empty.grad_weights)
        self.assertEqual(vetoed.mse_loss, 0.0)

    def test_veto_multiplier_weighting_precision(self) -> None:
        records = [rec for rec in _scaled_fixture(count=12, seed=106) if rec.is_usable]
        weights = (1.1, 0.4, -0.6, 1.9, -1.1, 1.3)
        bias = 26.0
        half_mults = {rec.canonical_key: 0.5 for rec in records}
        full_red = finalize_reduction(reduce_scaled_records(records, weights, bias))
        half_red = finalize_reduction(reduce_scaled_records(records, weights, bias, veto_multipliers=half_mults))
        self.assertAlmostEqual(full_red.grad_bias, half_red.grad_bias, delta=1e-12)
        self.assertAlmostEqual(half_red.total_weight, 0.5 * full_red.total_weight, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
