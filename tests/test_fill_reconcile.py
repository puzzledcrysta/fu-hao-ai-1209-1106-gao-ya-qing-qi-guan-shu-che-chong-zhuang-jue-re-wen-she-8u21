"""Unit tests for fill_reconcile alignment telemetry, anomalous holds, and bank retraction."""

from __future__ import annotations

import random
import unittest

from h2_tube_thermal.fill_reconcile.contracts import ReconcilePolicy
from h2_tube_thermal.fill_reconcile.service import (
    commit_filling_batch,
    compute_payload_digest,
    retract_late_bank,
    rollback_filling_curve,
    summarize_reconcile_history,
)
from h2_tube_thermal.gas_bench.service import generate_synthetic_trailer_samples
from h2_tube_thermal.ramp_accum.contracts import RampModelState
from h2_tube_thermal.trailer_db.service import TrailerDbStore


class TestFillReconcile(unittest.TestCase):
    def test_anomalous_fill_batch_hold_and_late_bank_retraction(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            before_ckpt = store.get_active_checkpoint()
            anomalous = generate_synthetic_trailer_samples(
                count=16,
                seed=301,
                num_banks=1,
                blank_ratio=0.0,
                overheat_bank="bank_a",
            )
            held_outcome = commit_filling_batch(
                store,
                batch_id="hold-batch-01",
                samples=anomalous,
                expected_version=before_ckpt.state_version,
                reconcile_policy=ReconcilePolicy(max_veto_ratio=0.4),
            )
            self.assertEqual(held_outcome.status, "held")
            self.assertTrue(len(held_outcome.reconcile.hold_reasons) > 0)
            # Active checkpoint must remain untouched when batch is held
            self.assertEqual(store.get_active_checkpoint().state_version, before_ckpt.state_version)
            self.assertEqual(store.get_active_checkpoint().weights, before_ckpt.weights)

            # Commit a normal multi-bank batch, then retract late bank_c
            normal = generate_synthetic_trailer_samples(count=24, seed=302, blank_ratio=0.1)
            base_state = RampModelState(
                weights=before_ckpt.weights,
                bias=before_ckpt.bias,
                step=before_ckpt.step,
            )
            committed = commit_filling_batch(
                store,
                batch_id="good-batch-02",
                samples=normal,
                expected_version=before_ckpt.state_version,
            )
            self.assertEqual(committed.status, "committed")
            retracted = retract_late_bank(
                store,
                batch_id="good-batch-02",
                bottle_bank="bank_c",
                baseline_state=base_state,
                original_samples=normal,
            )
            self.assertEqual(retracted.retracted_bank, "bank_c")
            self.assertGreater(retracted.new_state_version, committed.state_version)
            self.assertLess(retracted.remaining_active_cylinders, committed.reconcile.active_cylinders)
        finally:
            store.close()

    def test_end_to_end_commit_with_zero_parity_diff(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            samples = generate_synthetic_trailer_samples(count=32, seed=303)
            outcome = commit_filling_batch(
                store,
                batch_id="parity-commit-01",
                samples=samples,
                expected_version=1,
                micro_batch_size=5,
            )
            self.assertEqual(outcome.status, "committed")
            self.assertEqual(outcome.reconcile.parity_diff, 0.0)
            self.assertEqual(outcome.state_version, 2)
            self.assertEqual(outcome.step, 1)
        finally:
            store.close()

    def test_idempotent_commit_replay_from_cached_outcome(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            samples = generate_synthetic_trailer_samples(count=20, seed=304)
            first = commit_filling_batch(store, batch_id="idem-01", samples=samples, expected_version=1)
            second = commit_filling_batch(store, batch_id="idem-01", samples=samples, expected_version=1)
            self.assertFalse(first.was_idempotent_replay)
            self.assertTrue(second.was_idempotent_replay)
            self.assertEqual(first.weights, second.weights)
            self.assertEqual(first.state_version, second.state_version)
        finally:
            store.close()

    def test_payload_digest_order_invariance(self) -> None:
        samples = list(generate_synthetic_trailer_samples(count=18, seed=305))
        shuffled = list(samples)
        random.Random(88).shuffle(shuffled)
        d1 = compute_payload_digest(samples, cutoff_epoch=None, curve_version=1)
        d2 = compute_payload_digest(shuffled, cutoff_epoch=None, curve_version=1)
        self.assertEqual(d1, d2)

    def test_reconcile_history_summary_counts(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            samples = generate_synthetic_trailer_samples(count=16, seed=306)
            commit_filling_batch(store, batch_id="hist-01", samples=samples, expected_version=1)
            hot = generate_synthetic_trailer_samples(
                count=12, seed=307, num_banks=1, blank_ratio=0.0, overheat_bank="bank_a"
            )
            commit_filling_batch(
                store,
                batch_id="hist-hold",
                samples=hot,
                expected_version=2,
                reconcile_policy=ReconcilePolicy(max_veto_ratio=0.3),
            )
            summary = summarize_reconcile_history(store)
            self.assertEqual(summary["committed_count"], 1)
            self.assertEqual(summary["held_count"], 1)
            self.assertEqual(summary["max_reconcile_parity_diff"], 0.0)
        finally:
            store.close()

    def test_rollback_restores_pre_curve_weights_via_reconcile(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            s1 = generate_synthetic_trailer_samples(count=20, seed=308)
            c1 = commit_filling_batch(store, batch_id="rb-c1", samples=s1, expected_version=1)
            store.register_curve_version(
                curve_name="curve-v2-test",
                feature_means=(29.0, 294.0, 247.0, 2.5, 34.0, 40.0),
                feature_stds=(6.0, 12.0, 10.0, 1.2, 20.0, 6.0),
            )
            s2 = generate_synthetic_trailer_samples(count=20, seed=309, overheat_bank="bank_b")
            commit_filling_batch(
                store,
                batch_id="rb-c2",
                samples=s2,
                expected_version=store.get_active_checkpoint().state_version,
            )
            rb = rollback_filling_curve(store, target_curve_version=1)
            self.assertEqual(rb.restored_weights, c1.weights)
            self.assertEqual(store.get_active_checkpoint().weights, c1.weights)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
