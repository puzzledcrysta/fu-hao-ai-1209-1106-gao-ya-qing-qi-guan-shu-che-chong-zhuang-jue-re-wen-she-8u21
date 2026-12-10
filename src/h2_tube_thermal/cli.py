"""Command-line interface for demo, streaming benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from h2_tube_thermal.fill_reconcile.service import (
    commit_filling_batch,
    summarize_reconcile_history,
)
from h2_tube_thermal.gas_bench.service import (
    generate_synthetic_trailer_samples,
    run_fault_and_rollback_replay,
    run_five_mode_parity_verifier,
    run_streaming_memory_benchmark,
)
from h2_tube_thermal.http_api import H2ThermalApiApp, create_http_server
from h2_tube_thermal.trailer_db.service import TrailerDbStore


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="h2_tube_thermal",
        description="High-pressure hydrogen tube trailer adiabatic temperature-rise engine",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_cmd = subparsers.add_parser("demo", help="Run end-to-end filling micro-batch demo")
    demo_cmd.add_argument("--samples", type=int, default=32, help="Synthetic cylinder count")
    demo_cmd.add_argument("--micro-batch-size", type=int, default=6, help="Micro-batch width")
    demo_cmd.add_argument("--seed", type=int, default=1106, help="Deterministic RNG seed")
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite database path")

    bench_cmd = subparsers.add_parser("bench", help="Run 5-mode parity & bounded-memory benchmark")
    bench_cmd.add_argument("--items", type=int, default=600, help="Total streaming cylinder samples")
    bench_cmd.add_argument("--batches", type=int, default=30, help="Number of streaming batches")
    bench_cmd.add_argument("--seed", type=int, default=1106, help="Deterministic RNG seed")

    subparsers.add_parser(
        "fault-replay",
        help="Replay optimistic-lock, fencing-epoch, idempotency, rollback resubmission, and retraction tombstones",
    )

    serve_cmd = subparsers.add_parser("serve", help="Start standard-library HTTP API server")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=18485, help="Bind TCP port")
    serve_cmd.add_argument("--db", default=":memory:", help="SQLite database path")

    return parser


def run_demo_command(
    samples_count: int = 32,
    micro_batch_size: int = 6,
    seed: int = 1106,
    db_path: str = ":memory:",
) -> dict[str, Any]:
    """Execute end-to-end trailer filling batch ingestion, reconciliation, and parity check."""
    store = TrailerDbStore(db_path)
    try:
        samples = generate_synthetic_trailer_samples(
            count=samples_count,
            seed=seed,
            overheat_bank="bank_d",
        )
        outcome = commit_filling_batch(
            store,
            batch_id="demo-trailer-fill-001",
            samples=samples,
            expected_version=store.get_active_checkpoint().state_version,
            micro_batch_size=micro_batch_size,
        )
        parity = run_five_mode_parity_verifier(
            sample_count=min(64, max(24, samples_count)),
            micro_batch_size=micro_batch_size,
            seed=seed,
        )
        history = summarize_reconcile_history(store, limit=10)
        return {
            "command": "demo",
            "commit": outcome.to_dict(),
            "five_mode_parity": {
                "max_weight_diff": parity.max_weight_diff,
                "max_bias_diff": parity.max_bias_diff,
                "max_loss_diff": parity.max_loss_diff,
                "parity_passed": parity.parity_passed,
            },
            "reconcile_summary": history,
        }
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo_command(
            samples_count=args.samples,
            micro_batch_size=args.micro_batch_size,
            seed=args.seed,
            db_path=args.db,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["five_mode_parity"]["parity_passed"] else 1

    if args.command == "bench":
        summary = run_streaming_memory_benchmark(
            total_items=args.items,
            num_batches=args.batches,
            seed=args.seed,
        )
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
        return 0 if (summary.parity_report.parity_passed and summary.bounded_memory_ok) else 1

    if args.command == "fault-replay":
        replay = run_fault_and_rollback_replay()
        print(json.dumps(replay.to_dict(), ensure_ascii=False, indent=2))
        return 0 if replay.all_checks_passed else 1

    if args.command == "serve":
        store = TrailerDbStore(args.db)
        app = H2ThermalApiApp(store=store)
        server = create_http_server(host=args.host, port=args.port, app=app)
        bound_host, bound_port = server.server_address[:2]
        print(
            json.dumps(
                {
                    "status": "listening",
                    "host": bound_host,
                    "port": bound_port,
                    "db": args.db,
                }
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            store.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
