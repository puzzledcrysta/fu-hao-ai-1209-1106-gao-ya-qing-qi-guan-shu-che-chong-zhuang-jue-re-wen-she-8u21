"""Micro-batch gradient accumulation scheduler, norm clipping, and step-size decay."""

from h2_tube_thermal.ramp_accum.contracts import (
    RampModelState,
    RampUpdateConfig,
    RampUpdateStep,
)
from h2_tube_thermal.ramp_accum.service import (
    MicroBatchAccumulator,
    apply_gradient_update,
    clip_gradient_vector,
    compute_decayed_lr,
    max_state_delta,
    run_micro_batch_accumulation,
    run_sharded_bank_accumulation,
)

__all__ = [
    "MicroBatchAccumulator",
    "RampModelState",
    "RampUpdateConfig",
    "RampUpdateStep",
    "apply_gradient_update",
    "clip_gradient_vector",
    "compute_decayed_lr",
    "max_state_delta",
    "run_micro_batch_accumulation",
    "run_sharded_bank_accumulation",
]
