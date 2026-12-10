"""SQLite WAL storage engine with optimistic locking, idempotency, and rollback isolation."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from h2_tube_thermal.trailer_db.contracts import (
    CommitLogEntry,
    FillCurveVersion,
    IdempotencyConflictError,
    OptimisticLockError,
    RollbackResult,
    StaleFencingRequestError,
    ThermalCheckpoint,
    VetoedBankRecord,
)

DEFAULT_FEATURE_MEANS: tuple[float, ...] = (28.0, 293.15, 248.15, 2.5, 35.0, 35.0)
DEFAULT_FEATURE_STDS: tuple[float, ...] = (6.5, 12.0, 10.0, 1.2, 20.0, 6.0)
DEFAULT_INITIAL_WEIGHTS: tuple[float, ...] = (1.15, 0.45, -0.85, 2.40, -1.65, 1.85)
DEFAULT_INITIAL_BIAS: float = 28.5

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS fill_curve_versions ("
    "curve_version INTEGER PRIMARY KEY, curve_name TEXT NOT NULL, "
    "max_temp_ceiling_k REAL NOT NULL, max_temp_rise_k REAL NOT NULL, "
    "feature_means_json TEXT NOT NULL, feature_stds_json TEXT NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS thermal_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, curve_version INTEGER NOT NULL, "
    "state_version INTEGER NOT NULL, step INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "bias REAL NOT NULL, last_loss REAL NOT NULL, batch_id TEXT NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, "
    "FOREIGN KEY (curve_version) REFERENCES fill_curve_versions(curve_version));"
    "CREATE TABLE IF NOT EXISTS trailer_commit_log ("
    "batch_id TEXT PRIMARY KEY, curve_version INTEGER NOT NULL, state_version INTEGER NOT NULL, "
    "payload_digest TEXT NOT NULL, status TEXT NOT NULL, active_cylinders INTEGER NOT NULL, "
    "blank_cylinders INTEGER NOT NULL, vetoed_count INTEGER NOT NULL, "
    "reconcile_diff REAL NOT NULL, retracted_bank TEXT NOT NULL DEFAULT '', "
    "response_json TEXT NOT NULL, created_at TEXT NOT NULL, "
    "FOREIGN KEY (curve_version) REFERENCES fill_curve_versions(curve_version));"
    "CREATE TABLE IF NOT EXISTS vetoed_banks ("
    "veto_id INTEGER PRIMARY KEY AUTOINCREMENT, curve_version INTEGER NOT NULL, "
    "state_version INTEGER NOT NULL, batch_id TEXT NOT NULL, trailer_id TEXT NOT NULL, "
    "bottle_bank TEXT NOT NULL, reason TEXT NOT NULL, peak_temp_k REAL NOT NULL, "
    "residual_z REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, "
    "is_retracted INTEGER NOT NULL DEFAULT 0, "
    "FOREIGN KEY (curve_version) REFERENCES fill_curve_versions(curve_version));"
    "CREATE TABLE IF NOT EXISTS store_meta ("
    "meta_key TEXT PRIMARY KEY, meta_value INTEGER NOT NULL);"
)

# Monotonic fencing token: bumped inside the rollback transaction so every late
# request produced before a rollback can be rejected even when state_version
# numbers are reused by the restored timeline.
_COMMIT_EPOCH_KEY = "commit_epoch"


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class TrailerDbStore:
    """Thread-safe SQLite WAL repository for filling curves and thermal checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 3000")
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate_legacy_schema()
        self._seed_default_curve()

    def _migrate_legacy_schema(self) -> None:
        """Add post-1.0 columns and seed the monotonic commit_epoch fencing token."""
        with self._lock:
            veto_cols = _table_columns(self._conn, "vetoed_banks")
            if "is_retracted" not in veto_cols:
                self._conn.execute("ALTER TABLE vetoed_banks ADD COLUMN is_retracted INTEGER NOT NULL DEFAULT 0")
            commit_cols = _table_columns(self._conn, "trailer_commit_log")
            if "resubmitted_at" not in commit_cols:
                self._conn.execute("ALTER TABLE trailer_commit_log ADD COLUMN resubmitted_at TEXT NOT NULL DEFAULT ''")
            if self._conn.execute(
                "SELECT 1 FROM store_meta WHERE meta_key = ?", (_COMMIT_EPOCH_KEY,)
            ).fetchone() is None:
                self._conn.execute(
                    "INSERT INTO store_meta (meta_key, meta_value) VALUES (?, 1)", (_COMMIT_EPOCH_KEY,)
                )

    def get_commit_epoch(self) -> int:
        """Return the current monotonic fencing epoch (bumped on every rollback)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_value FROM store_meta WHERE meta_key = ?", (_COMMIT_EPOCH_KEY,)
            ).fetchone()
            return int(row["meta_value"]) if row is not None else 1

    def _seed_default_curve(self) -> None:
        with self._lock:
            if self._conn.execute("SELECT COUNT(*) AS cnt FROM fill_curve_versions").fetchone()["cnt"] > 0:
                return
            now = _utc_now()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO fill_curve_versions VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                    (1, "sae-35mpa-t40-baseline", 358.15, 65.0, json.dumps(list(DEFAULT_FEATURE_MEANS)), json.dumps(list(DEFAULT_FEATURE_STDS)), now),
                )
                self._conn.execute(
                    "INSERT INTO thermal_checkpoints (curve_version, state_version, step, weights_json, bias, last_loss, batch_id, is_active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (1, 1, 0, json.dumps(list(DEFAULT_INITIAL_WEIGHTS)), DEFAULT_INITIAL_BIAS, 0.0, "bootstrap-v1", now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_curve_version(
        self,
        curve_name: str,
        feature_means: tuple[float, ...],
        feature_stds: tuple[float, ...],
        max_temp_ceiling_k: float = 358.15,
        max_temp_rise_k: float = 65.0,
        initial_weights: tuple[float, ...] | None = None,
        initial_bias: float | None = None,
    ) -> FillCurveVersion:
        """Create and activate a new filling curve version and initial checkpoint."""
        with self._lock:
            now = _utc_now()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                mx = int(self._conn.execute("SELECT COALESCE(MAX(curve_version), 0) AS mx FROM fill_curve_versions").fetchone()["mx"])
                new_ver = mx + 1
                active_ckpt = self._get_active_checkpoint_unlocked()
                next_state = (active_ckpt.state_version + 1) if active_ckpt else 1
                weights = initial_weights if initial_weights is not None else (active_ckpt.weights if active_ckpt else DEFAULT_INITIAL_WEIGHTS)
                bias = initial_bias if initial_bias is not None else (active_ckpt.bias if active_ckpt else DEFAULT_INITIAL_BIAS)
                step = active_ckpt.step if active_ckpt else 0
                self._conn.execute("UPDATE fill_curve_versions SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO fill_curve_versions VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                    (new_ver, curve_name, float(max_temp_ceiling_k), float(max_temp_rise_k), json.dumps([float(v) for v in feature_means]), json.dumps([float(v) for v in feature_stds]), now),
                )
                self._conn.execute(
                    "INSERT INTO thermal_checkpoints (curve_version, state_version, step, weights_json, bias, last_loss, batch_id, is_active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (new_ver, next_state, step, json.dumps([float(v) for v in weights]), float(bias), 0.0, f"curve-init-v{new_ver}", now),
                )
                self._conn.execute("COMMIT")
                return self.get_curve_version(new_ver)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_active_curve(self) -> FillCurveVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fill_curve_versions WHERE is_active = 1 ORDER BY curve_version DESC LIMIT 1").fetchone()
            if row is None:
                raise LookupError("No active fill curve version found")
            return self._row_to_curve(row)

    def get_curve_version(self, curve_version: int) -> FillCurveVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fill_curve_versions WHERE curve_version = ?", (int(curve_version),)).fetchone()
            if row is None:
                raise LookupError(f"Fill curve version {curve_version} does not exist")
            return self._row_to_curve(row)

    def list_curve_versions(self) -> tuple[FillCurveVersion, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM fill_curve_versions ORDER BY curve_version ASC").fetchall()
            return tuple(self._row_to_curve(row) for row in rows)

    def _get_active_checkpoint_unlocked(self) -> ThermalCheckpoint | None:
        row = self._conn.execute("SELECT * FROM thermal_checkpoints WHERE is_active = 1 ORDER BY state_version DESC, checkpoint_id DESC LIMIT 1").fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def get_active_checkpoint(self) -> ThermalCheckpoint:
        with self._lock:
            ckpt = self._get_active_checkpoint_unlocked()
            if ckpt is None:
                raise LookupError("No active thermal checkpoint found")
            return ckpt

    def get_commit_log(self, batch_id: str) -> CommitLogEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM trailer_commit_log WHERE batch_id = ?", (batch_id,)).fetchone()
            return self._row_to_commit(row) if row is not None else None

    def list_commit_logs(self, limit: int = 50) -> tuple[CommitLogEntry, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM trailer_commit_log ORDER BY state_version DESC, created_at DESC LIMIT ?", (int(limit),)).fetchall()
            return tuple(self._row_to_commit(row) for row in rows)

    def list_active_vetoed_banks(self) -> tuple[VetoedBankRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM vetoed_banks WHERE is_active = 1 ORDER BY veto_id ASC").fetchall()
            return tuple(self._row_to_veto(row) for row in rows)

    def list_vetoed_banks_for_batch(self, batch_id: str, bottle_bank: str) -> tuple[VetoedBankRecord, ...]:
        """Return every quarantine record (including inactive tombstones) for a batch/bank."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM vetoed_banks WHERE batch_id = ? AND bottle_bank = ? ORDER BY veto_id ASC",
                (batch_id, bottle_bank),
            ).fetchall()
            return tuple(self._row_to_veto(row) for row in rows)

    def commit_thermal_update(
        self, batch_id: str, payload_digest: str, expected_version: int, curve_version: int,
        new_weights: tuple[float, ...], new_bias: float, new_step: int, loss: float,
        active_cylinders: int, blank_cylinders: int, reconcile_diff: float,
        vetoed_banks: tuple[dict[str, Any], ...], response_payload: dict[str, Any],
        commit_status: str = "committed", expected_commit_epoch: int | None = None,
    ) -> tuple[ThermalCheckpoint, bool]:
        """Atomically commit a batch update with optimistic locking, fencing, and idempotency.

        Resubmission adjudication: a ``batch_id`` whose prior commit was invalidated by a
        rollback (``status='rolled_back'``) may be resubmitted with the *same* payload digest.
        It is fully re-adjudicated against the current state instead of returning the obsolete
        pre-rollback receipt. Any other ``batch_id`` reuse keeps strict idempotency semantics.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current_epoch = self.get_commit_epoch()
                if expected_commit_epoch is not None and int(expected_commit_epoch) != current_epoch:
                    raise StaleFencingRequestError(
                        f"Stale request epoch {expected_commit_epoch} rejected; current commit_epoch is {current_epoch}",
                        observed_epoch=int(expected_commit_epoch), current_epoch=current_epoch,
                    )

                existing = self._conn.execute(
                    "SELECT * FROM trailer_commit_log WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if existing is not None:
                    if existing["payload_digest"] != payload_digest:
                        raise IdempotencyConflictError(
                            f"Batch '{batch_id}' already committed with different digest"
                        )
                    if existing["status"] != "rolled_back":
                        ckpt = self._get_active_checkpoint_unlocked()
                        self._conn.execute("COMMIT")
                        assert ckpt is not None
                        return ckpt, True
                    # A rolled-back id with an identical payload is an eligible field resubmission:
                    # drop the obsolete receipt/vetoes and re-adjudicate against current state.

                current = self._get_active_checkpoint_unlocked()
                if current is None:
                    raise LookupError("Active thermal checkpoint missing")
                if current.state_version != expected_version:
                    raise OptimisticLockError(
                        f"Optimistic lock mismatch: expected {expected_version}, current {current.state_version}"
                    )

                now = _utc_now()
                if commit_status == "held":
                    if existing is not None:
                        self._conn.execute(
                            "UPDATE trailer_commit_log SET curve_version = ?, state_version = ?, "
                            "status = 'held', active_cylinders = ?, blank_cylinders = ?, vetoed_count = ?, "
                            "reconcile_diff = ?, retracted_bank = '', response_json = ?, resubmitted_at = ? "
                            "WHERE batch_id = ?",
                            (int(curve_version), current.state_version, int(active_cylinders), int(blank_cylinders),
                             len(vetoed_banks), float(reconcile_diff),
                             json.dumps(response_payload, sort_keys=True), now, batch_id),
                        )
                        self._conn.execute(
                            "UPDATE vetoed_banks SET is_active = 0 WHERE batch_id = ?", (batch_id,)
                        )
                    else:
                        self._conn.execute(
                            "INSERT INTO trailer_commit_log (batch_id, curve_version, state_version, "
                            "payload_digest, status, active_cylinders, blank_cylinders, vetoed_count, "
                            "reconcile_diff, retracted_bank, response_json, created_at, resubmitted_at) "
                            "VALUES (?, ?, ?, ?, 'held', ?, ?, ?, ?, '', ?, ?, '')",
                            (batch_id, int(curve_version), current.state_version, payload_digest,
                             int(active_cylinders), int(blank_cylinders), len(vetoed_banks),
                             float(reconcile_diff), json.dumps(response_payload, sort_keys=True), now),
                        )
                    self._conn.execute("COMMIT")
                    return current, False

                next_ver = current.state_version + 1
                self._conn.execute(
                    "INSERT INTO thermal_checkpoints (curve_version, state_version, step, weights_json, bias, "
                    "last_loss, batch_id, is_active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (int(curve_version), next_ver, int(new_step), json.dumps([float(v) for v in new_weights]),
                     float(new_bias), float(loss), batch_id, now),
                )
                for item in vetoed_banks:
                    self._conn.execute(
                        "INSERT INTO vetoed_banks (curve_version, state_version, batch_id, trailer_id, "
                        "bottle_bank, reason, peak_temp_k, residual_z, is_active, is_retracted, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)",
                        (int(curve_version), next_ver, batch_id, str(item["trailer_id"]), str(item["bottle_bank"]),
                         str(item["reason"]), float(item["peak_temp_k"]), float(item["residual_z"]), now),
                    )
                resp_ver = dict(response_payload)
                resp_ver["state_version"] = next_ver
                resp_ver["commit_epoch"] = current_epoch
                if existing is not None:
                    self._conn.execute(
                        "UPDATE trailer_commit_log SET curve_version = ?, state_version = ?, payload_digest = ?, "
                        "status = ?, active_cylinders = ?, blank_cylinders = ?, vetoed_count = ?, "
                        "reconcile_diff = ?, retracted_bank = '', response_json = ?, resubmitted_at = ? "
                        "WHERE batch_id = ?",
                        (int(curve_version), next_ver, payload_digest, commit_status, int(active_cylinders),
                         int(blank_cylinders), len(vetoed_banks), float(reconcile_diff),
                         json.dumps(resp_ver, sort_keys=True), now, batch_id),
                    )
                    self._conn.execute(
                        "UPDATE vetoed_banks SET is_active = 0 WHERE batch_id = ?", (batch_id,)
                    )
                else:
                    self._conn.execute(
                        "INSERT INTO trailer_commit_log (batch_id, curve_version, state_version, payload_digest, "
                        "status, active_cylinders, blank_cylinders, vetoed_count, reconcile_diff, retracted_bank, "
                        "response_json, created_at, resubmitted_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, '')",
                        (batch_id, int(curve_version), next_ver, payload_digest, commit_status,
                         int(active_cylinders), int(blank_cylinders), len(vetoed_banks), float(reconcile_diff),
                         json.dumps(resp_ver, sort_keys=True), now),
                    )
                updated = self._get_active_checkpoint_unlocked()
                self._conn.execute("COMMIT")
                assert updated is not None
                return updated, False
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_bank_batch(
        self, batch_id: str, bottle_bank: str, replacement_weights: tuple[float, ...],
        replacement_bias: float, replacement_loss: float,
    ) -> ThermalCheckpoint:
        """Retract a late/corrupted bottle bank from a committed batch and publish clean state."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute("SELECT 1 FROM trailer_commit_log WHERE batch_id = ?", (batch_id,)).fetchone() is None:
                    raise LookupError(f"Batch '{batch_id}' not found for bank retraction")
                current = self._get_active_checkpoint_unlocked()
                if current is None:
                    raise LookupError("Active checkpoint missing")
                now = _utc_now()
                self._conn.execute(
                    "UPDATE trailer_commit_log SET status = 'retracted', retracted_bank = ? WHERE batch_id = ?",
                    (bottle_bank, batch_id),
                )
                self._conn.execute(
                    "UPDATE vetoed_banks SET is_active = 0, is_retracted = 1 "
                    "WHERE batch_id = ? AND bottle_bank = ?",
                    (batch_id, bottle_bank),
                )
                next_ver = current.state_version + 1
                self._conn.execute(
                    "INSERT INTO thermal_checkpoints (curve_version, state_version, step, weights_json, bias, last_loss, batch_id, is_active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (current.curve_version, next_ver, current.step, json.dumps([float(v) for v in replacement_weights]), float(replacement_bias), float(replacement_loss), f"retract:{batch_id}:{bottle_bank}", now),
                )
                restored = self._get_active_checkpoint_unlocked()
                self._conn.execute("COMMIT")
                assert restored is not None
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_curve_version(
        self, target_curve_version: int | None = None, target_state_version: int | None = None,
    ) -> RollbackResult:
        """Atomically roll back active curve/checkpoint and purge dirty downstream state."""
        if target_curve_version is None and target_state_version is None:
            raise ValueError("Provide either target_curve_version or target_state_version")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if target_state_version is not None:
                    target_row = self._conn.execute("SELECT * FROM thermal_checkpoints WHERE state_version = ? ORDER BY checkpoint_id DESC LIMIT 1", (int(target_state_version),)).fetchone()
                    if target_row is None:
                        raise LookupError(f"State version {target_state_version} not found")
                    anchor_state, anchor_curve = int(target_row["state_version"]), int(target_row["curve_version"])
                else:
                    assert target_curve_version is not None
                    if self._conn.execute("SELECT 1 FROM fill_curve_versions WHERE curve_version = ?", (int(target_curve_version),)).fetchone() is None:
                        raise LookupError(f"Curve version {target_curve_version} not found")
                    target_row = self._conn.execute("SELECT * FROM thermal_checkpoints WHERE curve_version = ? ORDER BY state_version DESC, checkpoint_id DESC LIMIT 1", (int(target_curve_version),)).fetchone()
                    if target_row is None:
                        raise LookupError(f"No checkpoint found for curve version {target_curve_version}")
                    anchor_state, anchor_curve = int(target_row["state_version"]), int(target_curve_version)

                deact_ckpts = self._conn.execute(
                    "UPDATE thermal_checkpoints SET is_active = 0 "
                    "WHERE is_active = 1 AND (state_version > ? OR curve_version <> ?)",
                    (anchor_state, anchor_curve),
                ).rowcount
                self._conn.execute(
                    "UPDATE thermal_checkpoints SET is_active = 1 "
                    "WHERE state_version <= ? AND curve_version = ?",
                    (anchor_state, anchor_curve),
                )
                # Every commit outside the restored curve timeline is invalidated, including a
                # commit sharing the anchor state_version but belonging to a newer curve.
                deact_commits = self._conn.execute(
                    "UPDATE trailer_commit_log SET status = 'rolled_back' "
                    "WHERE status != 'rolled_back' AND (state_version > ? OR curve_version <> ?)",
                    (anchor_state, anchor_curve),
                ).rowcount
                cleared_vetoes = self._conn.execute("UPDATE vetoed_banks SET is_active = 0 WHERE state_version > ? AND is_active = 1", (anchor_state,)).rowcount
                # Reactivate vetoes that belong to the restored timeline, but never resurrect
                # bank retractions: their is_retracted tombstone survives every rollback.
                self._conn.execute(
                    "UPDATE vetoed_banks SET is_active = 1 "
                    "WHERE state_version <= ? AND curve_version <= ? AND is_retracted = 0",
                    (anchor_state, anchor_curve),
                )
                self._conn.execute("UPDATE fill_curve_versions SET is_active = 0")
                self._conn.execute("UPDATE fill_curve_versions SET is_active = 1 WHERE curve_version = ?", (anchor_curve,))
                self._conn.execute(
                    "UPDATE store_meta SET meta_value = meta_value + 1 WHERE meta_key = ?",
                    (_COMMIT_EPOCH_KEY,),
                )
                restored = self._get_active_checkpoint_unlocked()
                new_epoch = self.get_commit_epoch()
                self._conn.execute("COMMIT")
                assert restored is not None
                return RollbackResult(
                    target_curve_version=anchor_curve, restored_state_version=restored.state_version,
                    restored_step=restored.step, restored_weights=restored.weights, restored_bias=restored.bias,
                    deactivated_checkpoints=int(deact_ckpts), deactivated_commits=int(deact_commits),
                    cleared_vetoed_banks=int(cleared_vetoes), commit_epoch=int(new_epoch),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_curve(row: sqlite3.Row) -> FillCurveVersion:
        return FillCurveVersion(
            int(row["curve_version"]), str(row["curve_name"]), float(row["max_temp_ceiling_k"]),
            float(row["max_temp_rise_k"]), tuple(float(v) for v in json.loads(row["feature_means_json"])),
            tuple(float(v) for v in json.loads(row["feature_stds_json"])), bool(row["is_active"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> ThermalCheckpoint:
        return ThermalCheckpoint(
            int(row["checkpoint_id"]), int(row["curve_version"]), int(row["state_version"]), int(row["step"]),
            tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]), float(row["last_loss"]),
            str(row["batch_id"]), bool(row["is_active"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> CommitLogEntry:
        return CommitLogEntry(
            str(row["batch_id"]), int(row["curve_version"]), int(row["state_version"]), str(row["payload_digest"]),
            str(row["status"]), int(row["active_cylinders"]), int(row["blank_cylinders"]), int(row["vetoed_count"]),
            float(row["reconcile_diff"]), str(row["retracted_bank"]), str(row["response_json"]), str(row["created_at"]),
            str(row["resubmitted_at"]) if "resubmitted_at" in row.keys() else "",
        )

    @staticmethod
    def _row_to_veto(row: sqlite3.Row) -> VetoedBankRecord:
        return VetoedBankRecord(
            int(row["veto_id"]), int(row["curve_version"]), int(row["state_version"]), str(row["batch_id"]),
            str(row["trailer_id"]), str(row["bottle_bank"]), str(row["reason"]), float(row["peak_temp_k"]),
            float(row["residual_z"]), bool(row["is_active"]), str(row["created_at"]),
            bool(row["is_retracted"]) if "is_retracted" in row.keys() else False,
        )
