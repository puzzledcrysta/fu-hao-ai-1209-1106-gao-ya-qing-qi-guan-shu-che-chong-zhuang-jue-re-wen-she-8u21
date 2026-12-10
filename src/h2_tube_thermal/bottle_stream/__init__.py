"""Cylinder bank micro-batching, blank-slot tagging, and fill-window cutoff filtering."""

from h2_tube_thermal.bottle_stream.contracts import (
    FEATURE_NAMES,
    CylinderFillSample,
    CylinderMicroBatch,
    StreamWindowPolicy,
    StreamWindowReport,
    TaggedCylinderSample,
)
from h2_tube_thermal.bottle_stream.service import (
    build_micro_batches,
    canonical_cylinder_key,
    filter_and_tag_stream,
    pad_batch_with_blank_cylinders,
    partition_by_bottle_bank,
    sample_from_dict,
    sample_to_dict,
)

__all__ = [
    "FEATURE_NAMES",
    "CylinderFillSample",
    "CylinderMicroBatch",
    "StreamWindowPolicy",
    "StreamWindowReport",
    "TaggedCylinderSample",
    "build_micro_batches",
    "canonical_cylinder_key",
    "filter_and_tag_stream",
    "pad_batch_with_blank_cylinders",
    "partition_by_bottle_bank",
    "sample_from_dict",
    "sample_to_dict",
]
