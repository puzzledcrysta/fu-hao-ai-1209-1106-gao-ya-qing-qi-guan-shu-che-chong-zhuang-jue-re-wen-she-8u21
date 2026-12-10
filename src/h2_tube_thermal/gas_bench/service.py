"""Five-mode parity replay, rollback dirty-state fault replay, and memory benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample, StreamWindowPolicy
from h2_tube_thermal.bottle_stream.service import filter_and_tag_stream
from h2_tube_thermal.fill_reconcile.service import (
    commit_filling_batch,
    retract_late_bank,
    rollback_filling_curve,
)
from h2_tube_thermal.gas_bench.contracts import (
    BenchmarkSummary,
    FaultReplaySummary,
    ModeParitySnapshot,
    ParityReport,
)
from h2_tube_thermal.gas_scale.service import (
    fit_shift_invariant_profile,
    load_curve_scale_profile,
    scale_cylinder_records,
)
from h2_tube_thermal.manifold_agg.service import (
    finalize_reduction,
    merge_bank_partials,
    partial_from_canonical_dict,
    partial_to_canonical_dict,
    reduce_scaled_records,
)
from h2_tube_thermal.ramp_accum.contracts import RampModelState, RampUpdateConfig
from h2_tube_thermal.ramp_accum.service import (
    apply_gradient_update,
    max_state_delta,
    run_micro_batch_accumulation,
)
from h2_tube_thermal.thermal_veto.service import arbitrate_thermal_safety, build_veto_multiplier_map
from h2_tube_thermal.trailer_db.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    StaleFencingRequestError,
)
from h2_tube_thermal.trailer_db.service import TrailerDbStore


def generate_synthetic_trailer_samples(
    count: int, seed: int = 1106, trailer_prefix: str = "TR-H2", num_banks: int = 4,
    blank_ratio: float = 0.12, overheat_bank: str | None = None, kelvin_offset: float = 0.0,
    constant_target_pressure: bool = False, base_epoch: int = 1765000000,
) -> tuple[CylinderFillSample, ...]:
    """Generate deterministic high-pressure hydrogen tube trailer filling samples."""
    rng = random.Random(seed)
    banks = tuple(f"bank_{chr(ord('a') + idx)}" for idx in range(max(1, num_banks)))
    samples: list[CylinderFillSample] = []

    for idx in range(count):
        trailer_id = f"{trailer_prefix}-{(idx // 24) + 1:03d}"
        bank = banks[idx % len(banks)]
        slot = f"{bank[-1].upper()}-{idx + 1:04d}"
        is_blank = rng.random() < blank_ratio
        inlet_p = rng.uniform(22.0, 38.0)
        ambient_k = 282.0 + rng.uniform(0.0, 26.0) + kelvin_offset
        precool_k = 236.0 + rng.uniform(0.0, 22.0) + kelvin_offset
        ramp_rate = rng.uniform(0.9, 4.4)
        initial_soc = rng.uniform(12.0, 68.0)
        target_p = 35.0 if constant_target_pressure else rng.choice((20.0, 30.0, 35.0, 45.0))
        fill_mass = 0.0 if is_blank else rng.uniform(1.8, 5.6)

        true_rise = (
            18.5 + 0.32 * (target_p - 25.0) + 0.18 * (inlet_p - 28.0) + 3.6 * (ramp_rate - 2.0)
            - 0.14 * (initial_soc - 30.0) + 0.12 * ((ambient_k - kelvin_offset) - 293.15)
            - 0.16 * ((precool_k - kelvin_offset) - 248.15) + rng.gauss(0.0, 0.65)
        )
        if overheat_bank is not None and bank == overheat_bank and not is_blank:
            true_rise = 84.5 + rng.uniform(0.5, 4.0)

        samples.append(CylinderFillSample(
            trailer_id=trailer_id, bottle_bank=bank, cylinder_slot=slot,
            inlet_pressure_mpa=0.0 if is_blank else round(inlet_p, 4),
            ambient_temp_k=round(ambient_k, 4), pre_cool_temp_k=round(precool_k, 4),
            ramp_rate_mpa_min=0.0 if is_blank else round(ramp_rate, 4),
            initial_soc_pct=0.0 if is_blank else round(initial_soc, 4),
            target_pressure_mpa=0.0 if is_blank else round(target_p, 4),
            measured_temp_rise_k=0.0 if is_blank else round(max(4.0, true_rise), 4),
            fill_mass_kg=round(fill_mass, 4), is_blank_cylinder=is_blank, sample_epoch=base_epoch + idx * 3,
        ))
    return tuple(samples)


def run_five_mode_parity_verifier(
    sample_count: int = 96, micro_batch_size: int = 7, seed: int = 1106,
) -> ParityReport:
    """Verify exact numerical parity across single, micro, full, shuffled, and sharded modes."""
    samples = generate_synthetic_trailer_samples(count=sample_count, seed=seed)
    stream_rep = filter_and_tag_stream(samples, policy=StreamWindowPolicy())
    profile = fit_shift_invariant_profile(stream_rep.tagged_records)
    scaled_rep = scale_cylinder_records(stream_rep.tagged_records, profile)

    init_state = RampModelState(weights=(1.1, 0.4, -0.75, 2.2, -1.4, 1.6), bias=27.0, step=3)
    cfg = RampUpdateConfig(base_lr=0.06, decay_rate=0.04, l2_lambda=1e-3, max_grad_norm=5.0)
    mults = build_veto_multiplier_map(arbitrate_thermal_safety(scaled_rep.records, init_state.weights, init_state.bias))

    single_step = run_micro_batch_accumulation(scaled_rep.records, init_state, 1, cfg, mults)
    micro_step = run_micro_batch_accumulation(scaled_rep.records, init_state, micro_batch_size, cfg, mults)
    full_step = run_micro_batch_accumulation(scaled_rep.records, init_state, max(1, len(scaled_rep.records)), cfg, mults)

    shuffled_list = list(scaled_rep.records)
    random.Random(seed + 99).shuffle(shuffled_list)
    shuffled_step = run_micro_batch_accumulation(shuffled_list, init_state, micro_batch_size, cfg, mults)

    bank_groups: dict[str, list] = {}
    for rec in shuffled_list:
        bank_groups.setdefault(rec.sample.bottle_bank, []).append(rec)
    blobs = [
        partial_to_canonical_dict(reduce_scaled_records(grp, init_state.weights, init_state.bias, mults, bank_name))
        for bank_name, grp in sorted(bank_groups.items(), reverse=True)
    ]
    sharded_reduced = finalize_reduction(merge_bank_partials([partial_from_canonical_dict(b) for b in blobs], reject_duplicate_keys=True))
    sharded_step = apply_gradient_update(init_state, reduced=sharded_reduced, config=cfg)

    mode_pairs = (
        ("single_cylinder", single_step), ("micro_batch", micro_step), ("full_trailer", full_step),
        ("shuffled_arrival", shuffled_step), ("bank_sharded", sharded_step),
    )
    snapshots = tuple(
        ModeParitySnapshot(name, st.reduced_batch.active_count, st.reduced_batch.mse_loss, st.new_state.bias, st.new_state.weights, st.reduced_batch.canonical_fingerprint)
        for name, st in mode_pairs
    )
    ref = snapshots[0]
    max_w = max(max(abs(a - b) for a, b in zip(ref.weights, item.weights)) for item in snapshots[1:])
    max_b = max(abs(ref.bias - item.bias) for item in snapshots[1:])
    max_l = max(abs(ref.mse_loss - item.mse_loss) for item in snapshots[1:])
    fp_ok = all(item.fingerprint == ref.fingerprint for item in snapshots[1:])
    return ParityReport(
        sample_count=sample_count, active_count=ref.active_count, blank_count=scaled_rep.blank_count,
        micro_batch_size=micro_batch_size, modes=snapshots, max_weight_diff=max_w, max_bias_diff=max_b,
        max_loss_diff=max_l, all_fingerprints_match=fp_ok,
        parity_passed=(max_w <= 1e-12 and max_b <= 1e-12 and max_l <= 1e-12 and fp_ok),
    )


def run_fault_and_rollback_replay() -> FaultReplaySummary:
    """Replay lock conflicts, idempotency, late-bank retraction, and dirty-state rollback."""
    store = TrailerDbStore(":memory:")
    try:
        batch_1 = generate_synthetic_trailer_samples(count=24, seed=201)
        out_1 = commit_filling_batch(store, "replay-batch-001", batch_1, expected_version=1)

        # A second curve-1 batch landing after the rollback anchor; it gets invalidated later.
        resub_payload = generate_synthetic_trailer_samples(count=20, seed=205)
        commit_filling_batch(
            store, "replay-batch-resub", resub_payload, expected_version=out_1.state_version
        )

        lock_rejected = False
        try:
            commit_filling_batch(store, "replay-batch-stale", generate_synthetic_trailer_samples(16, 202), expected_version=1)
        except OptimisticLockError:
            lock_rejected = True

        replay_out = commit_filling_batch(store, "replay-batch-001", batch_1, expected_version=1)
        idempotent_ok = replay_out.was_idempotent_replay and replay_out.state_version == out_1.state_version and replay_out.weights == out_1.weights

        conflict_rejected = False
        try:
            commit_filling_batch(store, "replay-batch-001", generate_synthetic_trailer_samples(20, 203), expected_version=out_1.state_version)
        except IdempotencyConflictError:
            conflict_rejected = True

        store.register_curve_version("sae-45mpa-summer-v2", (30.0, 298.15, 245.15, 2.8, 32.0, 40.0), (6.0, 11.0, 9.5, 1.1, 18.0, 5.5))
        ckpt_v2_base = store.get_active_checkpoint()
        hot_batch = generate_synthetic_trailer_samples(24, 204, overheat_bank="bank_d", blank_ratio=0.0)
        out_2 = commit_filling_batch(store, "replay-batch-v2-hot", hot_batch, expected_version=ckpt_v2_base.state_version)
        vetoes_before = store.list_active_vetoed_banks()

        retract_res = retract_late_bank(
            store, "replay-batch-v2-hot", "bank_d",
            RampModelState(ckpt_v2_base.weights, ckpt_v2_base.bias, ckpt_v2_base.step), hot_batch,
        )
        retracted_ok = retract_res.new_state_version > out_2.state_version and retract_res.retracted_bank == "bank_d"

        rb = rollback_filling_curve(store, target_state_version=out_1.state_version)
        restored = store.get_active_checkpoint()
        clean_weights_ok = (
            max_state_delta(RampModelState(restored.weights, restored.bias, restored.step), RampModelState(out_1.weights, out_1.bias, out_1.step)) == 0.0
            and store.get_active_curve().curve_version == 1
        )
        cleared_vetoes_ok = len(vetoes_before) > 0 and len(store.list_active_vetoed_banks()) == 0

        # --- Rollback adjudication: old batch ids are open, but stale/divergent requests lose ---
        epoch_after_rb = store.get_commit_epoch()
        stale_epoch_rejected = False
        try:
            commit_filling_batch(
                store, "replay-batch-resub", resub_payload,
                expected_version=restored.state_version, expected_commit_epoch=epoch_after_rb - 1,
            )
        except StaleFencingRequestError:
            stale_epoch_rejected = True

        # The obsolete pre-rollback receipt must no longer be handed back for a rolled-back id.
        re_out = commit_filling_batch(
            store, "replay-batch-resub", resub_payload,
            expected_version=restored.state_version, expected_commit_epoch=epoch_after_rb,
        )
        re_adjudicated_ok = (
            not re_out.was_idempotent_replay
            and re_out.state_version == restored.state_version + 1
            and store.get_commit_log("replay-batch-resub").status == "committed"
        )

        # Same id + mutated payload remains an idempotency conflict even after rollback.
        digest_conflict_rejected = False
        try:
            commit_filling_batch(
                store, "replay-batch-resub",
                generate_synthetic_trailer_samples(20, 203),
                expected_version=re_out.state_version, expected_commit_epoch=epoch_after_rb,
            )
        except IdempotencyConflictError:
            digest_conflict_rejected = True

        # Re-adjudicated outcome must equal a clean rerun from the same rolled-back anchor.
        clean_store = TrailerDbStore(":memory:")
        try:
            clean_anchor = commit_filling_batch(clean_store, "clean-anchor", batch_1, expected_version=1)
            clean_rerun = commit_filling_batch(
                clean_store, "clean-rerun", resub_payload, expected_version=clean_anchor.state_version
            )
            clean_rerun_ok = (
                clean_rerun.weights == re_out.weights
                and clean_rerun.bias == re_out.bias
                and clean_rerun.step == re_out.step
                and max_state_delta(
                    RampModelState(re_out.weights, re_out.bias, re_out.step),
                    RampModelState(clean_rerun.weights, clean_rerun.bias, clean_rerun.step),
                )
                == 0.0
            )
        finally:
            clean_store.close()

        # A retracted bank quarantine must never be resurrected by further rollbacks.
        rollback_filling_curve(store, target_state_version=1)
        rollback_filling_curve(store, target_curve_version=1)
        all_veto_rows = store.list_vetoed_banks_for_batch("replay-batch-v2-hot", "bank_d")
        retract_tombstone_ok = (
            bool(all_veto_rows)
            and all((row.is_retracted and not row.is_active) for row in all_veto_rows)
        )
        # The retracted bank_d stays dead even though later rollbacks restore other timelines.
        retract_survives_rollback_ok = retract_tombstone_ok and not any(
            veto.bottle_bank == "bank_d" and veto.is_active for veto in store.list_active_vetoed_banks()
        )

        all_ok = all((
            lock_rejected, idempotent_ok, conflict_rejected, retracted_ok, clean_weights_ok,
            cleared_vetoes_ok, stale_epoch_rejected, digest_conflict_rejected, re_adjudicated_ok,
            clean_rerun_ok, retract_survives_rollback_ok,
        ))
        return FaultReplaySummary(
            lock_rejected, idempotent_ok, conflict_rejected, retracted_ok,
            clean_weights_ok, cleared_vetoes_ok, rb.deactivated_checkpoints,
            stale_epoch_rejected, digest_conflict_rejected, re_adjudicated_ok,
            clean_rerun_ok, retract_survives_rollback_ok, all_ok,
        )
    finally:
        store.close()


def run_streaming_memory_benchmark(total_items: int = 600, num_batches: int = 30, seed: int = 1106) -> BenchmarkSummary:
    """Run an O(N) streaming micro-batch benchmark with tracemalloc memory bounds."""
    if total_items <= 0 or num_batches <= 0:
        raise ValueError("total_items and num_batches must be positive")
    store = TrailerDbStore(":memory:")
    try:
        profile = load_curve_scale_profile(store)
        ckpt = store.get_active_checkpoint()
        state = RampModelState(ckpt.weights, ckpt.bias, ckpt.step)
        cfg = RampUpdateConfig(base_lr=0.05, decay_rate=0.03)
        chunk_size, remainder = divmod(total_items, num_batches)
        chunk_size = max(1, chunk_size)
        processed_active = 0
        processed_blanks = 0

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        early_peak = 0
        start_ns = time.perf_counter_ns()
        warmup = max(2, num_batches // 5)

        for idx in range(num_batches):
            cur = chunk_size + (1 if idx < remainder else 0)
            chunk = generate_synthetic_trailer_samples(cur, seed=seed + idx, base_epoch=1765000000 + idx * 1000)
            srep = filter_and_tag_stream(chunk, StreamWindowPolicy())
            crep = scale_cylinder_records(srep.tagged_records, profile)
            step = run_micro_batch_accumulation(crep.records, state, max(1, min(8, cur)), cfg)
            state = step.new_state
            processed_active += step.reduced_batch.active_count
            processed_blanks += crep.blank_count
            if idx + 1 == warmup:
                _, early_peak = tracemalloc.get_traced_memory()

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        _, final_peak = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        early_kib = max(1.0, early_peak / 1024.0)
        final_kib = final_peak / 1024.0
        growth = final_kib / early_kib
        parity = run_five_mode_parity_verifier(min(96, max(24, total_items // 4)), 7, seed)
        return BenchmarkSummary(
            total_items, num_batches, processed_active, processed_blanks, elapsed_ms,
            total_items / max(elapsed_ms / 1000.0, 1e-6), early_kib, final_kib, growth,
            (final_kib < 16384.0 and growth <= 4.0), parity,
        )
    finally:
        store.close()
