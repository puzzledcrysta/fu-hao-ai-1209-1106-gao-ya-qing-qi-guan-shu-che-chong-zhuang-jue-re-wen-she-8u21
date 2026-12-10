"""Unit tests for thermal_veto overheating-bank arbitration and ceiling quarantine."""

from __future__ import annotations

import random
import unittest

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample
from h2_tube_thermal.bottle_stream.service import filter_and_tag_stream
from h2_tube_thermal.gas_scale.service import (
    fit_shift_invariant_profile,
    scale_cylinder_records,
)
from h2_tube_thermal.thermal_veto.contracts import ThermalVetoPolicy
from h2_tube_thermal.thermal_veto.service import (
    arbitrate_thermal_safety,
    build_veto_multiplier_map,
    extract_quarantine_payloads,
)


def _make_records(
    overheat_slots: dict[int, float] | None = None,
    kelvin_shift: float = 0.0,
):
    overheat_slots = overheat_slots or {}
    samples = []
    for idx in range(16):
        bank = f"bank_{chr(ord('a') + (idx % 4))}"
        rise = overheat_slots.get(idx, 28.0 + (idx % 3) * 0.4)
        samples.append(
            CylinderFillSample(
                trailer_id="TR-H2-30",
                bottle_bank=bank,
                cylinder_slot=f"V-{idx:02d}",
                inlet_pressure_mpa=28.0 + (idx % 4) * 1.5,
                ambient_temp_k=295.15 + kelvin_shift,
                pre_cool_temp_k=248.15 + kelvin_shift,
                ramp_rate_mpa_min=2.2 + (idx % 3) * 0.2,
                initial_soc_pct=30.0 + idx,
                target_pressure_mpa=35.0,
                measured_temp_rise_k=rise,
                fill_mass_kg=3.5,
                is_blank_cylinder=False,
                sample_epoch=9000 + idx,
            )
        )
    tagged = filter_and_tag_stream(samples).tagged_records
    profile = fit_shift_invariant_profile(tagged)
    return scale_cylinder_records(tagged, profile).records


class TestThermalVeto(unittest.TestCase):
    def test_liner_ceiling_breach_triggers_bank_quarantine(self) -> None:
        # Bank d slots are indices 3, 7, 11, 15; push them past 358.15 K ceiling
        records = _make_records(overheat_slots={3: 72.0, 7: 74.0, 11: 71.0, 15: 73.0})
        audit = arbitrate_thermal_safety(
            records,
            weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            bias=28.4,
            policy=ThermalVetoPolicy(max_temp_ceiling_k=358.15, max_temp_rise_k=65.0),
        )
        self.assertEqual(audit.vetoed_count, 4)
        self.assertEqual(len(audit.quarantined_banks), 1)
        self.assertEqual(audit.quarantined_banks[0].bottle_bank, "bank_d")
        payloads = extract_quarantine_payloads(audit)
        self.assertEqual(payloads[0]["bottle_bank"], "bank_d")
        mults = build_veto_multiplier_map(audit)
        for rec in records:
            if rec.sample.bottle_bank == "bank_d":
                self.assertEqual(mults[rec.canonical_key], 0.0)

    def test_moderate_excursion_smooth_downweighting(self) -> None:
        records = _make_records(overheat_slots={2: 31.2})
        audit = arbitrate_thermal_safety(
            records,
            weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            bias=28.4,
            policy=ThermalVetoPolicy(downweight_z=2.5, hard_veto_z=6.0, mad_floor_k=0.75),
        )
        self.assertEqual(audit.downweighted_count, 1)
        self.assertEqual(audit.vetoed_count, 0)
        target_dec = [d for d in audit.decisions if d.decision == "downweighted"][0]
        self.assertGreater(target_dec.weight_multiplier, 0.15)
        self.assertLess(target_dec.weight_multiplier, 1.0)

    def test_extreme_residual_outlier_hard_veto(self) -> None:
        records = _make_records(overheat_slots={5: 50.0})
        audit = arbitrate_thermal_safety(
            records,
            weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            bias=28.4,
            policy=ThermalVetoPolicy(hard_veto_z=5.0, mad_floor_k=0.75),
        )
        self.assertEqual(audit.vetoed_count, 1)
        vetoed_dec = [d for d in audit.decisions if d.decision == "vetoed"][0]
        self.assertEqual(vetoed_dec.weight_multiplier, 0.0)
        self.assertTrue(vetoed_dec.reason.startswith("residual_outlier_z_"))

    def test_shifted_kelvin_baseline_avoids_false_ceiling_veto(self) -> None:
        records = _make_records(kelvin_shift=1e8)
        audit = arbitrate_thermal_safety(
            records,
            weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            bias=28.4,
        )
        self.assertEqual(audit.vetoed_count, 0)
        self.assertEqual(audit.accepted_count, 16)

    def test_order_invariant_median_mad_arbitration(self) -> None:
        records = _make_records(overheat_slots={1: 31.5, 9: 71.0})
        shuffled = list(records)
        random.Random(33).shuffle(shuffled)
        a1 = arbitrate_thermal_safety(records, weights=(0.2, 0.1, -0.1, 0.3, -0.2, 0.1), bias=28.0)
        a2 = arbitrate_thermal_safety(shuffled, weights=(0.2, 0.1, -0.1, 0.3, -0.2, 0.1), bias=28.0)
        self.assertEqual(a1.multipliers, a2.multipliers)
        self.assertEqual(a1.median_residual_k, a2.median_residual_k)
        self.assertEqual(a1.robust_scale_k, a2.robust_scale_k)

    def test_empty_and_all_blank_records_safe_noop(self) -> None:
        audit = arbitrate_thermal_safety((), weights=(0.0,) * 6, bias=20.0)
        self.assertEqual(audit.accepted_count, 0)
        self.assertEqual(audit.vetoed_count, 0)
        self.assertEqual(audit.quarantined_banks, ())


if __name__ == "__main__":
    unittest.main()
