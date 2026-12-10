"""Unit tests for gas_scale shift-invariant Kelvin scaling and sentinel isolation."""

from __future__ import annotations

import math
import random
import unittest

from h2_tube_thermal.bottle_stream.contracts import CylinderFillSample
from h2_tube_thermal.bottle_stream.service import filter_and_tag_stream
from h2_tube_thermal.gas_scale.service import (
    detect_sensor_fault,
    fit_shift_invariant_profile,
    load_curve_scale_profile,
    scale_cylinder_records,
)
from h2_tube_thermal.trailer_db.service import TrailerDbStore


def _build_samples(
    kelvin_shift: float = 0.0,
    constant_target: bool = False,
) -> list[CylinderFillSample]:
    rows: list[CylinderFillSample] = []
    for idx in range(12):
        rows.append(
            CylinderFillSample(
                trailer_id="TR-H2-10",
                bottle_bank=f"bank_{idx % 3}",
                cylinder_slot=f"S-{idx:02d}",
                inlet_pressure_mpa=24.0 + idx * 0.8,
                ambient_temp_k=285.15 + idx * 1.3 + kelvin_shift,
                pre_cool_temp_k=240.15 + idx * 0.9 + kelvin_shift,
                ramp_rate_mpa_min=1.2 + (idx % 4) * 0.6,
                initial_soc_pct=15.0 + idx * 3.5,
                target_pressure_mpa=35.0 if constant_target else 30.0 + (idx % 3) * 5.0,
                measured_temp_rise_k=22.0 + idx * 1.1,
                fill_mass_kg=3.0 + (idx % 3) * 0.4,
                is_blank_cylinder=False,
                sample_epoch=5000 + idx,
            )
        )
    return rows


class TestGasScale(unittest.TestCase):
    def test_large_baseline_kelvin_shift_invariance(self) -> None:
        base_records = filter_and_tag_stream(_build_samples(kelvin_shift=0.0)).tagged_records
        shifted_records = filter_and_tag_stream(_build_samples(kelvin_shift=1e8)).tagged_records

        base_profile = fit_shift_invariant_profile(base_records)
        shifted_profile = fit_shift_invariant_profile(shifted_records)

        self.assertAlmostEqual(base_profile.stds[1], shifted_profile.stds[1], delta=1e-7)
        self.assertAlmostEqual(base_profile.stds[2], shifted_profile.stds[2], delta=1e-7)

        base_scaled = scale_cylinder_records(base_records, base_profile)
        shifted_scaled = scale_cylinder_records(shifted_records, shifted_profile)
        for left, right in zip(base_scaled.records, shifted_scaled.records):
            for l_val, r_val in zip(left.features, right.features):
                self.assertAlmostEqual(l_val, r_val, delta=1e-7)

    def test_zero_variance_and_thermistor_sentinel_isolation(self) -> None:
        samples = _build_samples(constant_target=True)
        samples.append(
            CylinderFillSample(
                trailer_id="TR-H2-10",
                bottle_bank="bank_0",
                cylinder_slot="FAULT-SENTINEL",
                inlet_pressure_mpa=30.0,
                ambient_temp_k=-999.0,
                pre_cool_temp_k=248.15,
                ramp_rate_mpa_min=2.0,
                initial_soc_pct=20.0,
                target_pressure_mpa=35.0,
                measured_temp_rise_k=25.0,
                fill_mass_kg=3.0,
                is_blank_cylinder=False,
                sample_epoch=6001,
            )
        )
        samples.append(
            CylinderFillSample(
                trailer_id="TR-H2-10",
                bottle_bank="bank_0",
                cylinder_slot="FAULT-NAN",
                inlet_pressure_mpa=30.0,
                ambient_temp_k=293.15,
                pre_cool_temp_k=float("nan"),
                ramp_rate_mpa_min=2.0,
                initial_soc_pct=20.0,
                target_pressure_mpa=35.0,
                measured_temp_rise_k=25.0,
                fill_mass_kg=3.0,
                is_blank_cylinder=False,
                sample_epoch=6002,
            )
        )

        tagged = filter_and_tag_stream(samples).tagged_records
        profile = fit_shift_invariant_profile(tagged)
        self.assertTrue(profile.zero_var_mask[5])
        self.assertEqual(profile.stds[5], 1.0)

        report = scale_cylinder_records(tagged, profile)
        self.assertEqual(report.usable_count, 12)
        self.assertEqual(report.sensor_fault_count, 2)
        self.assertIn("target_pressure_mpa", report.zero_var_features)
        for rec in report.records:
            for val in rec.features:
                self.assertTrue(math.isfinite(val))
            if rec.is_usable:
                self.assertEqual(rec.features[5], 0.0)
            else:
                self.assertEqual(rec.effective_weight, 0.0)

    def test_blank_cylinders_excluded_from_fitted_stats(self) -> None:
        base_samples = _build_samples()
        with_blanks = list(base_samples) + [
            CylinderFillSample(
                trailer_id="TR-H2-10",
                bottle_bank="bank_2",
                cylinder_slot=f"BLANK-{idx}",
                inlet_pressure_mpa=0.0,
                ambient_temp_k=500.0,
                pre_cool_temp_k=100.0,
                ramp_rate_mpa_min=0.0,
                initial_soc_pct=0.0,
                target_pressure_mpa=0.0,
                measured_temp_rise_k=0.0,
                fill_mass_kg=0.0,
                is_blank_cylinder=True,
                sample_epoch=7000 + idx,
            )
            for idx in range(5)
        ]
        p_base = fit_shift_invariant_profile(filter_and_tag_stream(base_samples).tagged_records)
        p_blank = fit_shift_invariant_profile(filter_and_tag_stream(with_blanks).tagged_records)
        self.assertEqual(p_base.means, p_blank.means)
        self.assertEqual(p_base.stds, p_blank.stds)

    def test_load_pinned_curve_version_from_trailer_db(self) -> None:
        store = TrailerDbStore(":memory:")
        try:
            store.register_curve_version(
                curve_name="sae-45mpa-zero-var-test",
                feature_means=(30.0, 295.0, 245.0, 2.0, 30.0, 45.0),
                feature_stds=(5.0, 10.0, 8.0, 1.0, 15.0, 0.0),
            )
            p1 = load_curve_scale_profile(store, curve_version=1)
            p2 = load_curve_scale_profile(store, curve_version=2)
            self.assertEqual(p1.curve_version, 1)
            self.assertEqual(p2.curve_version, 2)
            self.assertTrue(p2.zero_var_mask[5])
            self.assertEqual(p2.stds[5], 1.0)
        finally:
            store.close()

    def test_physical_bounds_sensor_fault_classification(self) -> None:
        bad_soc = _build_samples()[0]
        bad_soc = CylinderFillSample(**{**bad_soc.__dict__, "initial_soc_pct": 120.0})
        bad_pressure = CylinderFillSample(**{**bad_soc.__dict__, "initial_soc_pct": 20.0, "inlet_pressure_mpa": -2.0})
        self.assertEqual(detect_sensor_fault(bad_soc), "soc_out_of_bounds")
        self.assertEqual(detect_sensor_fault(bad_pressure), "negative_pressure_mpa")

    def test_order_invariant_profile_fitting(self) -> None:
        samples = _build_samples()
        shuffled = list(samples)
        random.Random(77).shuffle(shuffled)
        p_orig = fit_shift_invariant_profile(filter_and_tag_stream(samples).tagged_records)
        p_shuf = fit_shift_invariant_profile(filter_and_tag_stream(shuffled).tagged_records)
        self.assertEqual(p_orig.means, p_shuf.means)
        self.assertEqual(p_orig.stds, p_shuf.stds)


if __name__ == "__main__":
    unittest.main()
