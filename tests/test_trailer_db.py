"""Unit tests for trailer_db SQLite WAL persistence, locking, idempotency, and rollback."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from h2_tube_thermal.trailer_db.contracts import IdempotencyConflictError, OptimisticLockError
from h2_tube_thermal.trailer_db.service import TrailerDbStore


class TestTrailerDb(unittest.TestCase):
    def test_optimistic_lock_idempotency_and_rollback_quarantine(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            self.assertEqual(store.get_active_checkpoint().state_version, 1)
            ckpt_v2, replayed = store.commit_thermal_update(
                "db-batch-01", "digest-aaa", 1, 1, (1.2, 0.5, -0.8, 2.3, -1.5, 1.9),
                29.0, 1, 4.2, 16, 2, 0.0, (), {"status": "committed"},
            )
            self.assertFalse(replayed)
            self.assertEqual(ckpt_v2.state_version, 2)

            with self.assertRaises(OptimisticLockError):
                store.commit_thermal_update(
                    "db-batch-stale", "digest-bbb", 1, 1, (1.0,) * 6, 20.0, 2, 3.0, 10, 0, 0.0, (), {},
                )

            ckpt_replay, replayed_again = store.commit_thermal_update(
                "db-batch-01", "digest-aaa", 1, 1, (9.9,) * 6, 99.0, 99, 99.0, 16, 2, 0.0, (), {"status": "committed"},
            )
            self.assertTrue(replayed_again)
            self.assertEqual(ckpt_replay.weights, ckpt_v2.weights)

            curve_v2 = store.register_curve_version(
                "sae-45mpa-v2", (30.0, 295.0, 245.0, 2.5, 30.0, 45.0), (5.0, 10.0, 8.0, 1.0, 15.0, 5.0),
            )
            self.assertEqual(curve_v2.curve_version, 2)
            v2_base = store.get_active_checkpoint()
            veto_item = {
                "trailer_id": "TR-H2-99", "bottle_bank": "bank_d",
                "reason": "liner_ceiling_breach_365.00K", "peak_temp_k": 365.0, "residual_z": 9.4,
            }
            store.commit_thermal_update(
                "db-batch-v2-hot", "digest-hot", v2_base.state_version, 2,
                (5.5, 4.4, 3.3, 2.2, 1.1, 0.5), 41.0, 2, 19.5, 12, 0, 0.0, (veto_item,), {"status": "committed"},
            )
            self.assertEqual(len(store.list_active_vetoed_banks()), 1)

            rb = store.rollback_curve_version(target_curve_version=1)
            self.assertEqual(rb.target_curve_version, 1)
            self.assertEqual(rb.restored_state_version, 2)
            self.assertEqual(rb.restored_weights, ckpt_v2.weights)
            self.assertEqual(rb.cleared_vetoed_banks, 1)
            self.assertEqual(len(store.list_active_vetoed_banks()), 0)
            self.assertEqual(store.get_active_curve().curve_version, 1)
        finally:
            store.close()

    def test_wal_mode_on_disk_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "trailer_wal.sqlite3"
            store = TrailerDbStore(db_file)
            try:
                store.commit_thermal_update(
                    "wal-b1", "d1", 1, 1, (1.1, 0.4, -0.7, 2.1, -1.3, 1.6),
                    28.0, 1, 2.5, 8, 1, 0.0, (), {"status": "committed"},
                )
            finally:
                store.close()

            conn = sqlite3.connect(str(db_file))
            try:
                self.assertEqual(str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower(), "wal")
            finally:
                conn.close()

            reopened = TrailerDbStore(db_file)
            try:
                self.assertEqual(reopened.get_active_checkpoint().state_version, 2)
            finally:
                reopened.close()

    def test_idempotency_conflict_rejects_mutated_payload(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            store.commit_thermal_update("dup-id", "digest-orig", 1, 1, (1.0,) * 6, 25.0, 1, 1.0, 6, 0, 0.0, (), {})
            with self.assertRaises(IdempotencyConflictError):
                store.commit_thermal_update("dup-id", "digest-mutated", 2, 1, (2.0,) * 6, 30.0, 2, 1.0, 6, 0, 0.0, (), {})
        finally:
            store.close()

    def test_late_bank_retraction_updates_checkpoint_and_clears_bank_veto(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            veto = {
                "trailer_id": "TR-1", "bottle_bank": "bank_c",
                "reason": "residual_outlier_z_6.20", "peak_temp_k": 340.0, "residual_z": 6.2,
            }
            store.commit_thermal_update("retract-target", "d-ret", 1, 1, (1.5,) * 6, 30.0, 1, 6.0, 12, 0, 0.0, (veto,), {})
            self.assertEqual(len(store.list_active_vetoed_banks()), 1)
            new_ckpt = store.retract_bank_batch("retract-target", "bank_c", (1.2,) * 6, 28.2, 2.1)
            self.assertEqual(new_ckpt.state_version, 3)
            self.assertEqual(len(store.list_active_vetoed_banks()), 0)
            entry = store.get_commit_log("retract-target")
            assert entry is not None
            self.assertEqual(entry.status, "retracted")
            self.assertEqual(entry.retracted_bank, "bank_c")
        finally:
            store.close()

    def test_register_multiple_curves_and_rollback_by_state_version(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            store.register_curve_version("curve-v2", (28.0, 293.0, 248.0, 2.5, 35.0, 35.0), (6.0, 12.0, 10.0, 1.2, 20.0, 6.0))
            store.register_curve_version("curve-v3", (32.0, 298.0, 244.0, 3.0, 30.0, 45.0), (6.0, 12.0, 10.0, 1.2, 20.0, 6.0))
            self.assertEqual(len(store.list_curve_versions()), 3)
            rb = store.rollback_curve_version(target_state_version=1)
            self.assertEqual(rb.target_curve_version, 1)
            self.assertEqual(rb.restored_state_version, 1)
        finally:
            store.close()

    def test_missing_curve_or_batch_raises_lookup_error(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            with self.assertRaises(LookupError):
                store.get_curve_version(999)
            with self.assertRaises(LookupError):
                store.retract_bank_batch("nonexistent", "bank_a", (0.0,) * 6, 0.0, 0.0)
            with self.assertRaises(ValueError):
                store.rollback_curve_version()
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
