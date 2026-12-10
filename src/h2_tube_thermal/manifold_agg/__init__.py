"""Deterministic exact-precision multi-bank reducer for 5-mode numerical parity."""

from h2_tube_thermal.manifold_agg.contracts import (
    BankPartialAccum,
    ReducedGradientBatch,
)
from h2_tube_thermal.manifold_agg.service import (
    empty_partial,
    finalize_reduction,
    max_reduction_delta,
    merge_bank_partials,
    partial_from_canonical_dict,
    partial_to_canonical_dict,
    reduce_scaled_records,
    reduce_sharded_by_bank,
)

__all__ = [
    "BankPartialAccum",
    "ReducedGradientBatch",
    "empty_partial",
    "finalize_reduction",
    "max_reduction_delta",
    "merge_bank_partials",
    "partial_from_canonical_dict",
    "partial_to_canonical_dict",
    "reduce_scaled_records",
    "reduce_sharded_by_bank",
]
