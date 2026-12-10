"""Shift-invariant Kelvin/pressure scaling, thermistor sentinel isolation, and zero-variance guard."""

from h2_tube_thermal.gas_scale.contracts import (
    THERMISTOR_SENTINELS,
    ScaleBatchReport,
    ScaledCylinderRecord,
    ScaleProfile,
)
from h2_tube_thermal.gas_scale.service import (
    detect_sensor_fault,
    fit_shift_invariant_profile,
    load_curve_scale_profile,
    scale_cylinder_records,
)

__all__ = [
    "THERMISTOR_SENTINELS",
    "ScaleBatchReport",
    "ScaleProfile",
    "ScaledCylinderRecord",
    "detect_sensor_fault",
    "fit_shift_invariant_profile",
    "load_curve_scale_profile",
    "scale_cylinder_records",
]
