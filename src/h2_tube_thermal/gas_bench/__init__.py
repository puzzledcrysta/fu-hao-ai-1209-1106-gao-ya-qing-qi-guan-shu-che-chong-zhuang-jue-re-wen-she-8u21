"""Five-mode parity verifier, concurrent rollback fault replay, and memory benchmark."""

from h2_tube_thermal.gas_bench.contracts import (
    BenchmarkSummary,
    FaultReplaySummary,
    ModeParitySnapshot,
    ParityReport,
)
from h2_tube_thermal.gas_bench.service import (
    generate_synthetic_trailer_samples,
    run_fault_and_rollback_replay,
    run_five_mode_parity_verifier,
    run_streaming_memory_benchmark,
)

__all__ = [
    "BenchmarkSummary",
    "FaultReplaySummary",
    "ModeParitySnapshot",
    "ParityReport",
    "generate_synthetic_trailer_samples",
    "run_fault_and_rollback_replay",
    "run_five_mode_parity_verifier",
    "run_streaming_memory_benchmark",
]
