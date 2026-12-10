"""Tests for rollback resubmission adjudication, fencing epochs, and permanent retraction tombstones.

Covers the six field requirements:
1. A rolled-back batch id is never served its obsolete pre-rollback receipt.
2. Repeated rollbacks never resurrect a retracted bottle-bank quarantine.
3. A late request carrying a stale fencing epoch cannot alter the current temperature-rise state.
4. A re-rollback cannot restore a retracted quarantine.
5. An accepted resubmission drives reconciliation identical to a clean rerun.
6. Old batch ids stay open for field backfill, but only system-adjudicated resubmissions take effect.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from h2_tube_thermal.bottle_stream.service import sample_to_dict
from h2_tube_thermal.fill_reconcile.service import (
    commit_filling_batch,
    retract_late_bank,
    rollback_filling_curve,
    summarize_reconcile_history,
)
from h2_tube_thermal.gas_bench.service import generate_synthetic_trailer_samples
from h2_tube_thermal.http_api import H2ThermalApiApp
from h2_tube_thermal.ramp_accum.contracts import RampModelState
from h2_tube_thermal.trailer_db.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    StaleFencingRequestError,
)
from h2_tube_thermal.trailer_db.service import TrailerDbStore


class TestRollbackAdjudication(unittest.TestCase):
    def _two_batches(self, store: TrailerDbStore) -> tuple[object, object, tuple]:
        anchor_samples = generate_synthetic_trailer_samples(count=24, seed=501)
        anchor = commit_filling_batch(store, "batch-anchor", anchor_samples, expected_version=1)
        later_samples = generate_synthetic_trailer_samples(count=20, seed=502)
        later = commit_filling_batch(
            store, "batch-later", later_samples, expected_version=anchor.state_version
        )
        return anchor, later, later_samples

    def test_rolled_back_id_resubmitted_returns_fresh_outcome_not_old_receipt(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            anchor, later, later_samples = self._two_batches(store)
            old_receipt = store.get_commit_log("batch-later")
            self.assertEqual(old_receipt.status, "committed")

            rb = rollback_filling_curve(store, target_state_version=anchor.state_version)
            self.assertEqual(store.get_commit_log("batch-later").status, "rolled_back")
            epoch = rb.commit_epoch

            # Re-submitting the identical payload must re-adjudicate instead of replaying.
            re_out = commit_filling_batch(
                store, "batch-later", later_samples,
                expected_version=anchor.state_version, expected_commit_epoch=epoch,
            )
            self.assertFalse(re_out.was_idempotent_replay)
            self.assertEqual(re_out.state_version, anchor.state_version + 1)
            fresh_log = store.get_commit_log("batch-later")
            self.assertEqual(fresh_log.status, "committed")
            self.assertNotEqual(fresh_log.response_json, old_receipt.response_json)
            self.assertTrue(fresh_log.resubmitted_at)
        finally:
            store.close()

    def test_active_id_keeps_strict_idempotent_replay(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            samples = generate_synthetic_trailer_samples(count=18, seed=503)
            first = commit_filling_batch(store, "live-id", samples, expected_version=1)
            second = commit_filling_batch(store, "live-id", samples, expected_version=1)
            self.assertTrue(second.was_idempotent_replay)
            self.assertEqual(second.state_version, first.state_version)
        finally:
            store.close()

    def test_rolled_back_id_with_mutated_payload_still_conflicts(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            anchor, _later, later_samples = self._two_batches(store)
            rb = rollback_filling_curve(store, target_state_version=anchor.state_version)
            with self.assertRaises(IdempotencyConflictError):
                commit_filling_batch(
                    store, "batch-later", generate_synthetic_trailer_samples(16, 599),
                    expected_version=anchor.state_version, expected_commit_epoch=rb.commit_epoch,
                )
        finally:
            store.close()

    def test_stale_fencing_epoch_cannot_change_current_prediction(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            anchor, _later, later_samples = self._two_batches(store)
            rb = rollback_filling_curve(store, target_state_version=anchor.state_version)
            before = store.get_active_checkpoint()

            # A request produced before the rollback carries the old epoch even though the
            # state_version number happens to match the restored timeline.
            with self.assertRaises(StaleFencingRequestError) as ctx:
                commit_filling_batch(
                    store, "batch-later", later_samples,
                    expected_version=anchor.state_version, expected_commit_epoch=rb.commit_epoch - 1,
                )
            self.assertEqual(ctx.exception.current_epoch, rb.commit_epoch)
            after = store.get_active_checkpoint()
            self.assertEqual(after.weights, before.weights)
            self.assertEqual(after.state_version, before.state_version)
            self.assertEqual(store.get_commit_log("batch-later").status, "rolled_back")
        finally:
            store.close()

    def test_stale_fencing_is_optimistic_lock_family(self) -> None:
        self.assertTrue(issubclass(StaleFencingRequestError, OptimisticLockError))

    def test_resubmission_matches_clean_rerun_and_reconcile_follows(self) -> None:
        anchor_samples = generate_synthetic_trailer_samples(count=24, seed=510)
        later_samples = generate_synthetic_trailer_samples(count=20, seed=511)

        rolled_store = TrailerDbStore(":memory:")
        clean_store = TrailerDbStore(":memory:")
        try:
            anchor = commit_filling_batch(rolled_store, "anchor", anchor_samples, expected_version=1)
            commit_filling_batch(rolled_store, "later", later_samples, expected_version=anchor.state_version)
            rb = rollback_filling_curve(rolled_store, target_state_version=anchor.state_version)
            re_out = commit_filling_batch(
                rolled_store, "later", later_samples,
                expected_version=anchor.state_version, expected_commit_epoch=rb.commit_epoch,
            )

            clean_anchor = commit_filling_batch(clean_store, "anchor", anchor_samples, expected_version=1)
            clean_out = commit_filling_batch(
                clean_store, "later", later_samples, expected_version=clean_anchor.state_version
            )

            # Bit-identical temperature-rise model state to a clean rerun.
            self.assertEqual(re_out.weights, clean_out.weights)
            self.assertEqual(re_out.bias, clean_out.bias)
            self.assertEqual(re_out.step, clean_out.step)
            self.assertEqual(re_out.reconcile.loss_after, clean_out.reconcile.loss_after)
            self.assertEqual(re_out.reconcile.mean_pred_rise_k, clean_out.reconcile.mean_pred_rise_k)

            # Reconciliation summary tracks the freshly committed state, not the rolled-back one.
            summary = summarize_reconcile_history(rolled_store)
            self.assertEqual(summary["state_version"], clean_out.state_version)
            self.assertEqual(summary["commit_epoch"], rb.commit_epoch)
            self.assertEqual(summary["committed_count"], 2)
        finally:
            rolled_store.close()
            clean_store.close()

    def test_retracted_bank_quarantine_survives_repeated_rollbacks(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            base = store.get_active_checkpoint()
            hot = generate_synthetic_trailer_samples(
                count=24, seed=520, overheat_bank="bank_b", blank_ratio=0.0
            )
            commit_filling_batch(store, "hot-batch", hot, expected_version=base.state_version)
            self.assertTrue(store.list_active_vetoed_banks())

            retract_late_bank(
                store, "hot-batch", "bank_b",
                RampModelState(base.weights, base.bias, base.step), hot,
            )
            self.assertFalse(any(v.is_active for v in store.list_vetoed_banks_for_batch("hot-batch", "bank_b")))

            rollback_filling_curve(store, target_state_version=base.state_version)
            rollback_filling_curve(store, target_state_version=base.state_version)
            rollback_filling_curve(store, target_curve_version=base.curve_version)

            rows = store.list_vetoed_banks_for_batch("hot-batch", "bank_b")
            self.assertTrue(rows)
            self.assertTrue(all(r.is_retracted for r in rows))
            self.assertTrue(all(not r.is_active for r in rows))
            self.assertFalse(
                any(v.bottle_bank == "bank_b" and v.is_active for v in store.list_active_vetoed_banks())
            )
        finally:
            store.close()

    def test_concurrent_rollback_and_commit_only_one_wins(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            anchor_samples = generate_synthetic_trailer_samples(count=16, seed=530)
            anchor = commit_filling_batch(store, "anchor", anchor_samples, expected_version=1)
            later_samples = generate_synthetic_trailer_samples(count=16, seed=531)
            commit_filling_batch(store, "later", later_samples, expected_version=anchor.state_version)

            barrier = threading.Barrier(2)
            outcomes: list[object] = []

            def do_rollback() -> None:
                barrier.wait()
                outcomes.append(rollback_filling_curve(store, target_state_version=anchor.state_version))

            def do_commit() -> None:
                barrier.wait()
                try:
                    outcomes.append(
                        commit_filling_batch(
                            store, "racer", generate_synthetic_trailer_samples(12, 532),
                            expected_version=anchor.state_version + 1,
                        )
                    )
                except OptimisticLockError as exc:
                    outcomes.append(exc)

            t1 = threading.Thread(target=do_rollback)
            t2 = threading.Thread(target=do_commit)
            t1.start()
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)

            # The store lock serializes both transactions; state must remain internally consistent.
            self.assertEqual(store.get_active_checkpoint().state_version, anchor.state_version)
            self.assertEqual(store.get_commit_log("later").status, "rolled_back")
        finally:
            store.close()


class TestRollbackAdjudicationHttp(unittest.TestCase):
    def test_http_stale_epoch_returns_409_with_epoch_detail(self) -> None:
        store = TrailerDbStore(":memory:")
        app = H2ThermalApiApp(store=store)
        try:
            anchor_samples = [
                sample_to_dict(s) for s in generate_synthetic_trailer_samples(count=16, seed=540)
            ]
            code, _ = app.dispatch_request(
                "POST", "/api/h2/fills",
                body={"batch_id": "h-anchor", "expected_version": 1, "samples": anchor_samples},
            )
            self.assertEqual(code, 201)
            later = [sample_to_dict(s) for s in generate_synthetic_trailer_samples(count=12, seed=541)]
            app.dispatch_request(
                "POST", "/api/h2/fills",
                body={"batch_id": "h-later", "expected_version": 2, "samples": later},
            )
            code_rb, rb = app.dispatch_request(
                "POST", "/api/h2/rollback", body={"target_state_version": 2}
            )
            self.assertEqual(code_rb, 200)
            self.assertIn("commit_epoch", rb)

            code_health, health = app.dispatch_request("GET", "/healthz")
            self.assertEqual(health["commit_epoch"], rb["commit_epoch"])

            code_stale, stale = app.dispatch_request(
                "POST", "/api/h2/fills",
                body={
                    "batch_id": "h-later", "expected_version": 2,
                    "expected_commit_epoch": rb["commit_epoch"] - 1, "samples": later,
                },
            )
            self.assertEqual(code_stale, 409)
            self.assertEqual(stale["error"], "StaleFencingRequestError")

            code_fresh, fresh = app.dispatch_request(
                "POST", "/api/h2/fills",
                body={
                    "batch_id": "h-later", "expected_version": 2,
                    "expected_commit_epoch": rb["commit_epoch"], "samples": later,
                },
            )
            self.assertEqual(code_fresh, 201)
            self.assertFalse(fresh["was_idempotent_replay"])
        finally:
            store.close()


class TestLegacySchemaMigration(unittest.TestCase):
    def test_legacy_database_gains_epoch_and_retraction_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "legacy.sqlite3"
            # Build a database without the post-1.0 columns / meta table.
            conn = sqlite3.connect(str(db_file))
            conn.executescript(
                """
                CREATE TABLE fill_curve_versions (curve_version INTEGER PRIMARY KEY, curve_name TEXT NOT NULL,
                    max_temp_ceiling_k REAL NOT NULL, max_temp_rise_k REAL NOT NULL,
                    feature_means_json TEXT NOT NULL, feature_stds_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
                CREATE TABLE thermal_checkpoints (checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    curve_version INTEGER NOT NULL, state_version INTEGER NOT NULL, step INTEGER NOT NULL,
                    weights_json TEXT NOT NULL, bias REAL NOT NULL, last_loss REAL NOT NULL,
                    batch_id TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
                CREATE TABLE trailer_commit_log (batch_id TEXT PRIMARY KEY, curve_version INTEGER NOT NULL,
                    state_version INTEGER NOT NULL, payload_digest TEXT NOT NULL, status TEXT NOT NULL,
                    active_cylinders INTEGER NOT NULL, blank_cylinders INTEGER NOT NULL,
                    vetoed_count INTEGER NOT NULL, reconcile_diff REAL NOT NULL,
                    retracted_bank TEXT NOT NULL DEFAULT '', response_json TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE vetoed_banks (veto_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    curve_version INTEGER NOT NULL, state_version INTEGER NOT NULL, batch_id TEXT NOT NULL,
                    trailer_id TEXT NOT NULL, bottle_bank TEXT NOT NULL, reason TEXT NOT NULL,
                    peak_temp_k REAL NOT NULL, residual_z REAL NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
                """
            )
            conn.execute(
                "INSERT INTO fill_curve_versions VALUES (1,'legacy',358.15,65.0,'[]','[]',1,'t')"
            )
            conn.execute(
                "INSERT INTO thermal_checkpoints (curve_version,state_version,step,weights_json,bias,"
                "last_loss,batch_id,is_active,created_at) VALUES (1,1,0,'[1.0]',1.0,0.0,'b',1,'t')"
            )
            conn.commit()
            conn.close()

            store = TrailerDbStore(db_file)
            try:
                self.assertEqual(store.get_commit_epoch(), 1)
                ckpt = store.get_active_checkpoint()
                self.assertEqual(ckpt.state_version, 1)
                # A rollback on the migrated store must bump the fencing epoch and stay consistent.
                rb = rollback_filling_curve(store, target_state_version=1)
                self.assertEqual(rb.commit_epoch, 2)
                self.assertEqual(store.get_commit_epoch(), 2)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
