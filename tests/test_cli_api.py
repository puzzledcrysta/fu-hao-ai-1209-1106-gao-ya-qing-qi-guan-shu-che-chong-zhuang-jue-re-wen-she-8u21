"""Unit tests for CLI commands and standard-library ThreadingHTTPServer JSON API."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from h2_tube_thermal.bottle_stream.service import sample_to_dict
from h2_tube_thermal.cli import main as cli_main
from h2_tube_thermal.gas_bench.service import generate_synthetic_trailer_samples
from h2_tube_thermal.http_api import H2ThermalApiApp, create_http_server
from h2_tube_thermal.trailer_db.service import TrailerDbStore


class TestCliApi(unittest.TestCase):
    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv in (
            ["demo", "--samples", "20", "--micro-batch-size", "5"],
            ["bench", "--items", "80", "--batches", "8"],
            ["fault-replay"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertIsInstance(payload, dict)

    def test_api_healthz_routes_and_curves_dispatch(self) -> None:
        store = TrailerDbStore(":memory:")
        app = H2ThermalApiApp(store=store)
        try:
            code_h, health = app.dispatch_request("GET", "/healthz")
            self.assertEqual(code_h, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_curve_version"], 1)

            code_r, routes = app.dispatch_request("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/h2/fills", paths)
            self.assertIn("/api/h2/rollback", paths)

            code_c, curves = app.dispatch_request("GET", "/api/h2/curves")
            self.assertEqual(code_c, 200)
            self.assertEqual(len(curves["curves"]), 1)
            self.assertEqual(curves["active_checkpoint"]["state_version"], 1)
        finally:
            store.close()

    def test_api_post_fills_and_idempotent_replay_dispatch(self) -> None:
        store = TrailerDbStore(":memory:")
        app = H2ThermalApiApp(store=store)
        try:
            samples = [
                sample_to_dict(item)
                for item in generate_synthetic_trailer_samples(count=16, seed=401)
            ]
            body = {
                "batch_id": "api-fill-001",
                "expected_version": 1,
                "micro_batch_size": 4,
                "samples": samples,
            }
            code_1, res_1 = app.dispatch_request("POST", "/api/h2/fills", body=body)
            self.assertEqual(code_1, 201)
            self.assertEqual(res_1["status"], "committed")
            self.assertEqual(res_1["state_version"], 2)

            code_2, res_2 = app.dispatch_request("POST", "/api/h2/fills", body=body)
            self.assertEqual(code_2, 200)
            self.assertTrue(res_2["was_idempotent_replay"])
            self.assertEqual(res_2["weights"], res_1["weights"])
        finally:
            store.close()

    def test_api_optimistic_lock_conflict_returns_409(self) -> None:
        store = TrailerDbStore(":memory:")
        app = H2ThermalApiApp(store=store)
        try:
            samples = [
                sample_to_dict(item)
                for item in generate_synthetic_trailer_samples(count=12, seed=402)
            ]
            code, res = app.dispatch_request(
                "POST",
                "/api/h2/fills",
                body={
                    "batch_id": "api-stale-01",
                    "expected_version": 99,
                    "samples": samples,
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(res["error"], "OptimisticLockError")
        finally:
            store.close()

    def test_api_rollback_and_reconcile_dispatch(self) -> None:
        store = TrailerDbStore(":memory:")
        app = H2ThermalApiApp(store=store)
        try:
            s1 = [sample_to_dict(x) for x in generate_synthetic_trailer_samples(count=16, seed=403)]
            app.dispatch_request(
                "POST",
                "/api/h2/fills",
                body={"batch_id": "api-b1", "expected_version": 1, "samples": s1},
            )
            code_rec, rec = app.dispatch_request("GET", "/api/h2/reconcile?limit=5")
            self.assertEqual(code_rec, 200)
            self.assertEqual(rec["committed_count"], 1)

            code_rb, rb = app.dispatch_request(
                "POST",
                "/api/h2/rollback",
                body={"target_state_version": 1},
            )
            self.assertEqual(code_rb, 200)
            self.assertEqual(rb["status"], "rolled_back")
            self.assertEqual(rb["restored_state_version"], 1)
        finally:
            store.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        store = TrailerDbStore(":memory:")
        app = H2ThermalApiApp(store=store)
        server = create_http_server(host="127.0.0.1", port=0, app=app)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
                self.assertEqual(data["service"], "h2_tube_thermal")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            store.close()


if __name__ == "__main__":
    unittest.main()
