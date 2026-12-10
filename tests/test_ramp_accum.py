"""Unit tests for ramp_accum micro-batch gradient accumulation, clipping, and decay."""

from __future__ import annotations

import math
import random
import unittest

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample
from h2_tube_thermal.bottle_stream.service import filter_and_tag_stream
from h2_tube_thermal.gas_scale.service import (
    fit_shift_invariant_profile,
    scale_cylinder_records,
)
from h2_tube_thermal.ramp_accum.contracts import RampModelState, RampUpdateConfig
from h2_tube_thermal.ramp_accum.service import (
    MicroBatchAccumulator,
    clip_gradient_vector,
    compute_decayed_lr,
    max_state_delta,
    run_micro_batch_accumulation,
    run_sharded_bank_accumulation,
)
from h2_tube_thermal.thermal_veto.contracts import ThermalVetoPolicy


def _scaled_batch(count: int = 24, extreme_rise: float | None = None, all_blank: bool = False):
    rng = random.Random(55)
    samples = []
    for idx in range(count):
        rise = extreme_rise if (extreme_rise is not None and idx % 4 == 3) else rng.uniform(22.0, 34.0)
        samples.append(
            CylinderFillSample(
                trailer_id="TR-H2-40",
                bottle_bank=f"bank_{chr(ord('a') + (idx % 4))}",
                cylinder_slot=f"R-{idx:02d}",
                inlet_pressure_mpa=0.0 if all_blank else rng.uniform(24.0, 36.0),
                ambient_temp_k=rng.uniform(285.0, 302.0),
                pre_cool_temp_k=rng.uniform(240.0, 255.0),
                ramp_rate_mpa_min=0.0 if all_blank else rng.uniform(1.2, 3.8),
                initial_soc_pct=0.0 if all_blank else rng.uniform(15.0, 60.0),
                target_pressure_mpa=0.0 if all_blank else rng.choice((30.0, 35.0, 45.0)),
                measured_temp_rise_k=0.0 if all_blank else rise,
                fill_mass_kg=0.0 if all_blank else rng.uniform(2.5, 4.8),
                is_blank_cylinder=all_blank,
                sample_epoch=10000 + idx,
            )
        )
    tagged = filter_and_tag_stream(samples).tagged_records
    profile = fit_shift_invariant_profile(tagged)
    return scale_cylinder_records(tagged, profile).records


class TestRampAccum(unittest.TestCase):
    def test_overheat_veto_gradient_clipping_and_decay(self) -> None:
        records = _scaled_batch(count=24, extreme_rise=450.0)
        init = RampModelState(weights=(1.0, 0.5, -0.5, 1.5, -1.0, 1.0), bias=25.0, step=0)
        cfg = RampUpdateConfig(base_lr=0.1, decay_rate=0.2, max_grad_norm=2.0)

        # Without veto, gradient clipping still strictly bounds the update norm
        clipped_step = run_micro_batch_accumulation(records, init, micro_batch_size=6, config=cfg)
        self.assertTrue(clipped_step.was_clipped)
        self.assertLessEqual(clipped_step.clipped_grad_norm, 2.0 + 1e-9)
        self.assertLessEqual(clipped_step.weight_delta_norm, cfg.base_lr * cfg.max_grad_norm + 1e-9)
        self.assertTrue(all(math.isfinite(w) for w in clipped_step.new_state.weights))

        # With thermal veto policy, extreme bank is vetoed before accumulation
        vetoed_step = run_micro_batch_accumulation(
            records,
            init,
            micro_batch_size=6,
            config=cfg,
            veto_policy=ThermalVetoPolicy(max_temp_ceiling_k=358.15, max_temp_rise_k=65.0),
        )
        self.assertEqual(vetoed_step.reduced_batch.vetoed_count, 6)
        self.assertLess(vetoed_step.raw_grad_norm, clipped_step.raw_grad_norm)

    def test_micro_batch_vs_full_batch_weight_equivalence(self) -> None:
        records = _scaled_batch(count=24)
        init = RampModelState(weights=(1.1, 0.3, -0.6, 2.0, -1.2, 1.4), bias=26.0, step=2)
        cfg = RampUpdateConfig(base_lr=0.07, decay_rate=0.05)

        step_full = run_micro_batch_accumulation(records, init, micro_batch_size=24, config=cfg)
        step_micro = run_micro_batch_accumulation(records, init, micro_batch_size=5, config=cfg)
        step_single = run_micro_batch_accumulation(records, init, micro_batch_size=1, config=cfg)

        self.assertEqual(max_state_delta(step_full.new_state, step_micro.new_state), 0.0)
        self.assertEqual(max_state_delta(step_full.new_state, step_single.new_state), 0.0)

    def test_sharded_bank_accumulation_matches_canonical(self) -> None:
        records = _scaled_batch(count=24)
        init = RampModelState(weights=(0.8, 0.2, -0.3, 1.7, -0.9, 1.1), bias=27.0, step=4)
        cfg = RampUpdateConfig(base_lr=0.05, decay_rate=0.1)

        micro = run_micro_batch_accumulation(records, init, micro_batch_size=4, config=cfg)
        sharded = run_sharded_bank_accumulation(records, init, config=cfg)
        self.assertEqual(max_state_delta(micro.new_state, sharded.new_state), 0.0)

    def test_blank_only_batch_preserves_state_and_step(self) -> None:
        records = _scaled_batch(count=8, all_blank=True)
        init = RampModelState(weights=(1.0, 0.5, -0.5, 1.5, -1.0, 1.0), bias=25.0, step=7)
        step = run_micro_batch_accumulation(records, init, micro_batch_size=4)
        self.assertTrue(step.skipped_update)
        self.assertEqual(step.new_state, init)

    def test_inverse_time_lr_decay_and_floor_bound(self) -> None:
        cfg = RampUpdateConfig(base_lr=0.1, decay_rate=0.5, min_lr=0.01)
        lr0 = compute_decayed_lr(0, cfg)
        lr2 = compute_decayed_lr(2, cfg)
        lr_far = compute_decayed_lr(1000, cfg)
        self.assertAlmostEqual(lr0, 0.1)
        self.assertAlmostEqual(lr2, 0.05)
        self.assertEqual(lr_far, 0.01)

    def test_stateful_accumulator_reset_between_steps(self) -> None:
        records = _scaled_batch(count=16)
        init = RampModelState(weights=(1.0, 0.2, -0.4, 1.2, -0.7, 0.9), bias=25.0, step=0)
        acc = MicroBatchAccumulator(init)
        acc.add_micro_batch(records[:8], bank_scope="b0")
        acc.add_micro_batch(records[8:], bank_scope="b1")
        self.assertEqual(acc.pending_partials, 2)
        res = acc.finalize_step(reject_duplicate_keys=True)
        self.assertEqual(acc.pending_partials, 0)
        self.assertEqual(res.new_state.step, 1)
        _, _, _, clipped_norm, clipped = clip_gradient_vector((3.0, 4.0, 0.0, 0.0, 0.0, 0.0), 0.0, 2.5)
        self.assertTrue(clipped)
        self.assertAlmostEqual(clipped_norm, 2.5, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
