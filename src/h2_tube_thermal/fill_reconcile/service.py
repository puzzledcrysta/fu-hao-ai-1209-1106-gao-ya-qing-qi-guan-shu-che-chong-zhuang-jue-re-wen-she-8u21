"""End-to-end pre/post-fill alignment reconciliation, hold enforcement, and bank retraction."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample, StreamWindowPolicy
from h2_tube_thermal.bottle_stream.service import (
    canonical_cylinder_key,
    filter_and_tag_stream,
    sample_to_dict,
)
from h2_tube_thermal.fill_reconcile.contracts import (
    FillCommitOutcome,
    ReconcilePolicy,
    ReconcileReport,
    RetractionOutcome,
)
from h2_tube_thermal.gas_scale.service import load_curve_scale_profile, scale_cylinder_records
from h2_tube_thermal.manifold_agg.service import (
    finalize_reduction,
    max_reduction_delta,
    reduce_scaled_records,
)
from h2_tube_thermal.ramp_accum.contracts import RampModelState, RampUpdateConfig
from h2_tube_thermal.ramp_accum.service import (
    apply_gradient_update,
    max_state_delta,
    run_micro_batch_accumulation,
)
from h2_tube_thermal.thermal_veto.contracts import ThermalVetoPolicy
from h2_tube_thermal.thermal_veto.service import (
    arbitrate_thermal_safety,
    build_veto_multiplier_map,
    extract_quarantine_payloads,
)
from h2_tube_thermal.trailer_db.contracts import (
    IdempotencyConflictError,
    RollbackResult,
    StaleFencingRequestError,
)
from h2_tube_thermal.trailer_db.service import TrailerDbStore


def compute_payload_digest(
    samples: Sequence[CylinderFillSample],
    cutoff_epoch: int | None,
    curve_version: int,
) -> str:
    """Compute an order-invariant SHA-256 digest of a filling batch payload."""
    canonical = [sample_to_dict(s) for s in sorted(samples, key=canonical_cylinder_key)]
    envelope = {"curve_version": int(curve_version), "cutoff_epoch": cutoff_epoch, "samples": canonical}
    return hashlib.sha256(json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _rehydrate_cached_outcome(batch_id: str, response_json: str) -> FillCommitOutcome:
    data = json.loads(response_json)
    rec = data["reconcile"]
    report = ReconcileReport(
        batch_id=str(rec["batch_id"]), curve_version=int(rec["curve_version"]), status=str(rec["status"]),
        parity_diff=float(rec["parity_diff"]), weight_delta_norm=float(rec["weight_delta_norm"]),
        loss_before=float(rec["loss_before"]), loss_after=float(rec["loss_after"]),
        mae_before_k=float(rec["mae_before_k"]), mae_after_k=float(rec["mae_after_k"]),
        mean_pred_rise_k=float(rec["mean_pred_rise_k"]), mean_measured_rise_k=float(rec["mean_measured_rise_k"]),
        active_cylinders=int(rec["active_cylinders"]), blank_cylinders=int(rec["blank_cylinders"]),
        cutoff_dropped=int(rec["cutoff_dropped"]), sensor_fault_count=int(rec["sensor_fault_count"]),
        vetoed_cylinders=int(rec["vetoed_cylinders"]), downweighted_cylinders=int(rec["downweighted_cylinders"]),
        veto_ratio=float(rec["veto_ratio"]),
        quarantined_banks=tuple(str(x) for x in rec["quarantined_banks"]),
        hold_reasons=tuple(str(x) for x in rec["hold_reasons"]),
    )
    return FillCommitOutcome(
        batch_id=batch_id, status=str(data["status"]), was_idempotent_replay=True,
        curve_version=int(data["curve_version"]), state_version=int(data["state_version"]),
        step=int(data["step"]), weights=tuple(float(v) for v in data["weights"]),
        bias=float(data["bias"]), reconcile=report,
    )


def commit_filling_batch(
    store: TrailerDbStore,
    batch_id: str,
    samples: Sequence[CylinderFillSample],
    expected_version: int | None = None,
    cutoff_epoch: int | None = None,
    micro_batch_size: int = 8,
    curve_version: int | None = None,
    update_config: RampUpdateConfig | None = None,
    reconcile_policy: ReconcilePolicy | None = None,
    veto_policy: ThermalVetoPolicy | None = None,
    expected_commit_epoch: int | None = None,
) -> FillCommitOutcome:
    """Run full ingestion, scaling, veto, gradient accumulation, reconciliation, and commit.

    Resubmission rule: an id whose prior commit was invalidated by a rollback is *not* served
    from the stale receipt. With an identical payload digest it is fully re-adjudicated against
    the current checkpoint; a different digest is rejected as an idempotency conflict. Active or
    held ids keep strict replay/conflict semantics. ``expected_commit_epoch`` fences off late
    requests produced before a rollback even when the state version number was reused.
    """
    profile = load_curve_scale_profile(store, curve_version=curve_version)
    digest = compute_payload_digest(samples, cutoff_epoch=cutoff_epoch, curve_version=profile.curve_version)

    # Fence late requests before any idempotency short-circuit: even a replay must not
    # resurrect a request whose epoch was invalidated by an intervening rollback.
    if expected_commit_epoch is not None:
        current_epoch = store.get_commit_epoch()
        if int(expected_commit_epoch) != current_epoch:
            raise StaleFencingRequestError(
                f"Stale request epoch {expected_commit_epoch} rejected; current commit_epoch is {current_epoch}",
                observed_epoch=int(expected_commit_epoch), current_epoch=current_epoch,
            )

    existing_log = store.get_commit_log(batch_id)
    if existing_log is not None:
        if existing_log.payload_digest != digest:
            raise IdempotencyConflictError(f"Batch '{batch_id}' already exists with a different payload digest")
        if existing_log.status != "rolled_back":
            # Only live receipts are replayed; rolled-back receipts are obsolete and re-adjudicated.
            return _rehydrate_cached_outcome(batch_id, existing_log.response_json)

    ckpt = store.get_active_checkpoint()
    target_expected = ckpt.state_version if expected_version is None else int(expected_version)
    stream_rep = filter_and_tag_stream(samples, StreamWindowPolicy(cutoff_epoch=cutoff_epoch, micro_batch_size=micro_batch_size))
    scale_rep = scale_cylinder_records(stream_rep.tagged_records, profile)

    base_state = RampModelState(weights=ckpt.weights, bias=ckpt.bias, step=ckpt.step)
    active_vpol = veto_policy or ThermalVetoPolicy(max_temp_ceiling_k=profile.max_temp_ceiling_k, max_temp_rise_k=profile.max_temp_rise_k)
    veto_audit = arbitrate_thermal_safety(scale_rep.records, weights=base_state.weights, bias=base_state.bias, policy=active_vpol)
    mults = build_veto_multiplier_map(veto_audit)

    cfg = update_config or RampUpdateConfig()
    micro_step = run_micro_batch_accumulation(scale_rep.records, base_state, micro_batch_size=micro_batch_size, config=cfg, veto_multipliers=mults)
    ref_reduced = finalize_reduction(reduce_scaled_records(scale_rep.records, base_state.weights, base_state.bias, mults, "canonical_ref"))
    ref_step = apply_gradient_update(base_state, reduced=ref_reduced, config=cfg)

    parity_diff = max(max_reduction_delta(micro_step.reduced_batch, ref_reduced), max_state_delta(micro_step.new_state, ref_step.new_state))
    post_eval = finalize_reduction(reduce_scaled_records(scale_rep.records, micro_step.new_state.weights, micro_step.new_state.bias, mults, "post_eval"))

    usable_total = scale_rep.usable_count
    veto_ratio = (veto_audit.vetoed_count / usable_total) if usable_total > 0 else 0.0
    rpol = reconcile_policy or ReconcilePolicy()

    hold_reasons: list[str] = []
    if not all(math.isfinite(w) for w in micro_step.new_state.weights) or not math.isfinite(micro_step.new_state.bias):
        hold_reasons.append("non_finite_parameters")
    if parity_diff > rpol.max_parity_diff:
        hold_reasons.append(f"parity_drift_{parity_diff:.3e}")
    if micro_step.weight_delta_norm > rpol.max_weight_delta_norm:
        hold_reasons.append(f"weight_jump_{micro_step.weight_delta_norm:.3f}")
    if post_eval.mse_loss > rpol.max_loss_ceiling:
        hold_reasons.append(f"post_loss_ceiling_{post_eval.mse_loss:.2f}")
    if usable_total > 0 and veto_ratio > rpol.max_veto_ratio:
        hold_reasons.append(f"excessive_veto_ratio_{veto_ratio:.2f}")

    status = "held" if hold_reasons else "committed"
    report = ReconcileReport(
        batch_id=batch_id, curve_version=profile.curve_version, status=status, parity_diff=parity_diff,
        weight_delta_norm=micro_step.weight_delta_norm, loss_before=micro_step.reduced_batch.mse_loss,
        loss_after=post_eval.mse_loss, mae_before_k=micro_step.reduced_batch.mae_temp_k,
        mae_after_k=post_eval.mae_temp_k, mean_pred_rise_k=post_eval.mean_pred_rise_k,
        mean_measured_rise_k=post_eval.mean_measured_rise_k, active_cylinders=micro_step.reduced_batch.active_count,
        blank_cylinders=scale_rep.blank_count, cutoff_dropped=stream_rep.cutoff_dropped_count,
        sensor_fault_count=scale_rep.sensor_fault_count, vetoed_cylinders=veto_audit.vetoed_count,
        downweighted_cylinders=veto_audit.downweighted_count, veto_ratio=veto_ratio,
        quarantined_banks=tuple(item.bottle_bank for item in veto_audit.quarantined_banks),
        hold_reasons=tuple(hold_reasons),
    )

    current_epoch = store.get_commit_epoch()
    provisional = FillCommitOutcome(
        batch_id=batch_id, status=status, was_idempotent_replay=False, curve_version=profile.curve_version,
        state_version=ckpt.state_version,
        step=ckpt.step if status == "held" else micro_step.new_state.step,
        weights=ckpt.weights if status == "held" else micro_step.new_state.weights,
        bias=ckpt.bias if status == "held" else micro_step.new_state.bias,
        reconcile=report,
    )
    provisional_payload = provisional.to_dict()
    provisional_payload["commit_epoch"] = current_epoch
    committed_ckpt, was_replay = store.commit_thermal_update(
        batch_id=batch_id, payload_digest=digest, expected_version=target_expected,
        curve_version=profile.curve_version, new_weights=micro_step.new_state.weights,
        new_bias=micro_step.new_state.bias, new_step=micro_step.new_state.step, loss=post_eval.mse_loss,
        active_cylinders=micro_step.reduced_batch.active_count, blank_cylinders=scale_rep.blank_count,
        reconcile_diff=parity_diff, vetoed_banks=extract_quarantine_payloads(veto_audit),
        response_payload=provisional_payload, commit_status=status,
        expected_commit_epoch=expected_commit_epoch,
    )
    return FillCommitOutcome(
        batch_id=batch_id, status=status, was_idempotent_replay=was_replay,
        curve_version=committed_ckpt.curve_version, state_version=committed_ckpt.state_version,
        step=committed_ckpt.step, weights=committed_ckpt.weights, bias=committed_ckpt.bias, reconcile=report,
    )


def retract_late_bank(
    store: TrailerDbStore, batch_id: str, bottle_bank: str, baseline_state: RampModelState,
    original_samples: Sequence[CylinderFillSample], cutoff_epoch: int | None = None,
    micro_batch_size: int = 8, update_config: RampUpdateConfig | None = None,
) -> RetractionOutcome:
    """Recompute a clean update excluding a late/retracted bottle bank and commit it."""
    profile = load_curve_scale_profile(store)
    stream_rep = filter_and_tag_stream(
        original_samples,
        StreamWindowPolicy(cutoff_epoch=cutoff_epoch, micro_batch_size=micro_batch_size, excluded_banks=(bottle_bank,)),
    )
    scale_rep = scale_cylinder_records(stream_rep.tagged_records, profile)
    veto_audit = arbitrate_thermal_safety(
        scale_rep.records, baseline_state.weights, baseline_state.bias,
        ThermalVetoPolicy(max_temp_ceiling_k=profile.max_temp_ceiling_k, max_temp_rise_k=profile.max_temp_rise_k),
    )
    mults = build_veto_multiplier_map(veto_audit)
    clean_step = run_micro_batch_accumulation(scale_rep.records, baseline_state, micro_batch_size, update_config or RampUpdateConfig(), mults)
    post_eval = finalize_reduction(reduce_scaled_records(scale_rep.records, clean_step.new_state.weights, clean_step.new_state.bias, mults, "retracted_eval"))
    new_ckpt = store.retract_bank_batch(batch_id, bottle_bank, clean_step.new_state.weights, clean_step.new_state.bias, post_eval.mse_loss)
    return RetractionOutcome(
        batch_id=batch_id, retracted_bank=bottle_bank, new_state_version=new_ckpt.state_version,
        remaining_active_cylinders=clean_step.reduced_batch.active_count,
        weights=new_ckpt.weights, bias=new_ckpt.bias, recomputed_loss=post_eval.mse_loss,
    )


def rollback_filling_curve(
    store: TrailerDbStore, target_curve_version: int | None = None, target_state_version: int | None = None,
) -> RollbackResult:
    """Roll back active curve/checkpoint and purge dirty downstream state."""
    return store.rollback_curve_version(target_curve_version=target_curve_version, target_state_version=target_state_version)


def summarize_reconcile_history(store: TrailerDbStore, limit: int = 20) -> dict[str, Any]:
    """Build an operational summary of recent fill commits, holds, and active vetoes."""
    commits = store.list_commit_logs(limit=limit)
    ckpt = store.get_active_checkpoint()
    curve = store.get_active_curve()
    vetoes = store.list_active_vetoed_banks()
    return {
        "active_curve_version": curve.curve_version,
        "active_curve_name": curve.curve_name,
        "state_version": ckpt.state_version,
        "commit_epoch": store.get_commit_epoch(),
        "step": ckpt.step,
        "committed_count": sum(1 for item in commits if item.status == "committed"),
        "held_count": sum(1 for item in commits if item.status == "held"),
        "retracted_count": sum(1 for item in commits if item.status == "retracted"),
        "active_vetoed_bank_count": len(vetoes),
        "max_reconcile_parity_diff": max((item.reconcile_diff for item in commits), default=0.0),
        "commits": [
            {
                "batch_id": c.batch_id, "curve_version": c.curve_version, "state_version": c.state_version,
                "status": c.status, "active_cylinders": c.active_cylinders, "blank_cylinders": c.blank_cylinders,
                "vetoed_count": c.vetoed_count, "reconcile_diff": c.reconcile_diff,
                "retracted_bank": c.retracted_bank, "created_at": c.created_at,
                "resubmitted_at": c.resubmitted_at,
            }
            for c in commits
        ],
    }
