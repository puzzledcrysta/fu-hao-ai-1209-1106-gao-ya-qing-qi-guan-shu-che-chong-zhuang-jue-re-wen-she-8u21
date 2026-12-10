"""Unit tests for gas_bench 5-mode parity verifier, fault replay, and memory benchmark."""

from __future__ import annotations

import unittest

from h2_tube_thermal.bottle_stream.service import filter_and_tag_stream
from h2_tube_thermal.gas_bench.service import (
    generate_synthetic_trailer_samples,
    run_fault_and_rollback_replay,
    run_five_mode_parity_verifier,
    run_streaming_memory_benchmark,
)
from h2_tube_thermal.gas_scale.service import (
    fit_shift_invariant_profile,
    scale_cylinder_records,
)


class TestGasBench(unittest.TestCase):
    def test_linear_streaming_bounded_memory_benchmark(self) -> None:
        summary = run_streaming_memory_benchmark(total_items=200, num_batches=10, seed=1106)
        self.assertEqual(summary.total_items, 200)
        self.assertEqual(summary.num_batches, 10)
        self.assertEqual(summary.processed_active + summary.processed_blanks, 200)
        self.assertTrue(summary.bounded_memory_ok)
        self.assertLess(summary.final_peak_kib, 16384.0)
        self.assertTrue(summary.parity_report.parity_passed)

    def test_five_mode_parity_verifier_zero_drift(self) -> None:
        report = run_five_mode_parity_verifier(sample_count=64, micro_batch_size=5, seed=1106)
        self.assertEqual(len(report.modes), 5)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.all_fingerprints_match)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_loss_diff, 0.0)

    def test_fault_and_rollback_replay_all_checks_pass(self) -> None:
        replay = run_fault_and_rollback_replay()
        self.assertTrue(replay.optimistic_lock_rejected)
        self.assertTrue(replay.idempotent_replay_preserved)
        self.assertTrue(replay.idempotency_conflict_rejected)
        self.assertTrue(replay.late_bank_retracted)
        self.assertTrue(replay.rollback_restored_clean_weights)
        self.assertTrue(replay.rollback_cleared_dirty_vetoes)
        self.assertTrue(replay.all_checks_passed)

    def test_synthetic_generator_determinism_and_overheat_injection(self) -> None:
        s1 = generate_synthetic_trailer_samples(count=20, seed=77, overheat_bank="bank_d")
        s2 = generate_synthetic_trailer_samples(count=20, seed=77, overheat_bank="bank_d")
        self.assertEqual(s1, s2)
        hot_vals = [
            rec.measured_temp_rise_k
            for rec in s1
            if rec.bottle_bank == "bank_d" and not rec.is_blank_cylinder
        ]
        self.assertTrue(all(val > 80.0 for val in hot_vals))

    def test_constant_target_pressure_zero_variance_parity(self) -> None:
        samples = generate_synthetic_trailer_samples(
            count=24,
            seed=88,
            constant_target_pressure=True,
            kelvin_offset=1e8,
        )
        tagged = filter_and_tag_stream(samples).tagged_records
        profile = fit_shift_invariant_profile(tagged)
        self.assertTrue(profile.zero_var_mask[5])
        scaled = scale_cylinder_records(tagged, profile)
        self.assertGreater(scaled.usable_count, 0)
        for rec in scaled.records:
            if rec.is_usable:
                self.assertEqual(rec.features[5], 0.0)

    def test_invalid_benchmark_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_streaming_memory_benchmark(total_items=0, num_batches=5)
        with self.assertRaises(ValueError):
            run_streaming_memory_benchmark(total_items=10, num_batches=0)


if __name__ == "__main__":
    unittest.main()
