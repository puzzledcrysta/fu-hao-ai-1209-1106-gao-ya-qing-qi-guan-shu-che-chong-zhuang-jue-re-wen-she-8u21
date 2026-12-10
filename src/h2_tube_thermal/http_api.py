"""Standard-library ThreadingHTTPServer JSON API for high-pressure hydrogen filling engine."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from h2_tube_thermal.bottle_stream.service import sample_from_dict
from h2_tube_thermal.fill_reconcile.contracts import ReconcilePolicy
from h2_tube_thermal.fill_reconcile.service import (
    commit_filling_batch,
    rollback_filling_curve,
    summarize_reconcile_history,
)
from h2_tube_thermal.trailer_db.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    RollbackAdjudicationError,
    StaleFencingRequestError,
)
from h2_tube_thermal.trailer_db.service import TrailerDbStore

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active curve version"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API route catalog"},
    {"method": "POST", "path": "/api/h2/fills", "description": "Submit hydrogen tube-trailer filling micro-batch"},
    {"method": "GET", "path": "/api/h2/curves", "description": "Inspect filling curves, checkpoint, and vetoed banks"},
    {"method": "POST", "path": "/api/h2/rollback", "description": "Roll back filling curve or state version cleanly"},
    {"method": "GET", "path": "/api/h2/reconcile", "description": "Fetch pre/post-fill reconciliation history"},
)


class H2ThermalApiApp:
    """Direct-dispatchable HTTP application backed by a TrailerDbStore."""

    def __init__(self, store: TrailerDbStore | None = None) -> None:
        self._owns_store = store is None
        self.store = store if store is not None else TrailerDbStore(os.environ.get("H2_TUBE_DB_PATH", ":memory:"))

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def dispatch_request(
        self, method: str, raw_path: str, body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route a request directly in-process and return (status_code, json_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()
        try:
            if verb == "GET" and path == "/healthz":
                return self._handle_healthz()
            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK.value, {"routes": list(REGISTERED_ROUTES)}
            if verb == "GET" and path == "/api/h2/curves":
                return self._handle_get_curves()
            if verb == "GET" and path == "/api/h2/reconcile":
                limit = max(1, min(200, int(query.get("limit", ["20"])[0])))
                return HTTPStatus.OK.value, summarize_reconcile_history(self.store, limit=limit)
            if verb == "POST" and path == "/api/h2/fills":
                return self._handle_post_fills(body or {})
            if verb == "POST" and path == "/api/h2/rollback":
                return self._handle_post_rollback(body or {})
            return HTTPStatus.NOT_FOUND.value, {"error": "route_not_found", "method": verb, "path": path}
        except StaleFencingRequestError as exc:
            return HTTPStatus.CONFLICT.value, {
                "error": "StaleFencingRequestError",
                "detail": str(exc),
                "observed_commit_epoch": exc.observed_epoch,
                "current_commit_epoch": exc.current_epoch,
            }
        except RollbackAdjudicationError as exc:
            return HTTPStatus.CONFLICT.value, {"error": "RollbackAdjudicationError", "detail": str(exc)}
        except (OptimisticLockError, IdempotencyConflictError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": type(exc).__name__, "detail": str(exc)}
        except LookupError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "resource_not_found", "detail": str(exc)}
        except (ValueError, TypeError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_request", "detail": str(exc)}

    def _handle_healthz(self) -> tuple[int, dict[str, Any]]:
        curve = self.store.get_active_curve()
        ckpt = self.store.get_active_checkpoint()
        return HTTPStatus.OK.value, {
            "status": "ok", "service": "h2_tube_thermal",
            "active_curve_version": curve.curve_version, "active_curve_name": curve.curve_name,
            "state_version": ckpt.state_version, "commit_epoch": self.store.get_commit_epoch(), "step": ckpt.step,
        }

    def _handle_get_curves(self) -> tuple[int, dict[str, Any]]:
        curves = self.store.list_curve_versions()
        ckpt = self.store.get_active_checkpoint()
        vetoes = self.store.list_active_vetoed_banks()
        return HTTPStatus.OK.value, {
            "curves": [
                {
                    "curve_version": c.curve_version, "curve_name": c.curve_name,
                    "max_temp_ceiling_k": c.max_temp_ceiling_k, "max_temp_rise_k": c.max_temp_rise_k,
                    "feature_means": list(c.feature_means), "feature_stds": list(c.feature_stds),
                    "is_active": c.is_active, "created_at": c.created_at,
                }
                for c in curves
            ],
            "active_checkpoint": {
                "checkpoint_id": ckpt.checkpoint_id, "curve_version": ckpt.curve_version,
                "state_version": ckpt.state_version, "step": ckpt.step,
                "weights": list(ckpt.weights), "bias": ckpt.bias,
                "last_loss": ckpt.last_loss, "batch_id": ckpt.batch_id,
            },
            "active_vetoed_banks": [
                {
                    "veto_id": v.veto_id, "curve_version": v.curve_version, "state_version": v.state_version,
                    "batch_id": v.batch_id, "trailer_id": v.trailer_id, "bottle_bank": v.bottle_bank,
                    "reason": v.reason, "peak_temp_k": v.peak_temp_k, "residual_z": v.residual_z,
                }
                for v in vetoes
            ],
        }

    def _handle_post_fills(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(body.get("batch_id", "")).strip()
        raw_samples = body.get("samples")
        if not batch_id:
            raise ValueError("batch_id is required")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ValueError("samples must be a non-empty list")
        samples = tuple(sample_from_dict(item) for item in raw_samples)
        rec_policy = (
            ReconcilePolicy(
                max_weight_delta_norm=float(body.get("max_weight_delta_norm", 3.5)),
                max_loss_ceiling=float(body.get("max_loss_ceiling", 400.0)),
                max_veto_ratio=float(body.get("max_veto_ratio", 0.6)),
            )
            if ("max_weight_delta_norm" in body or "max_loss_ceiling" in body) else None
        )
        outcome = commit_filling_batch(
            self.store, batch_id=batch_id, samples=samples,
            expected_version=int(body["expected_version"]) if body.get("expected_version") is not None else None,
            cutoff_epoch=int(body["cutoff_epoch"]) if body.get("cutoff_epoch") is not None else None,
            micro_batch_size=int(body.get("micro_batch_size", 8)),
            curve_version=int(body["curve_version"]) if body.get("curve_version") is not None else None,
            reconcile_policy=rec_policy,
            expected_commit_epoch=(
                int(body["expected_commit_epoch"])
                if body.get("expected_commit_epoch") is not None else None
            ),
        )
        return (HTTPStatus.OK.value if outcome.was_idempotent_replay else HTTPStatus.CREATED.value), outcome.to_dict()

    def _handle_post_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        result = rollback_filling_curve(
            self.store,
            target_curve_version=int(body["target_curve_version"]) if body.get("target_curve_version") is not None else None,
            target_state_version=int(body["target_state_version"]) if body.get("target_state_version") is not None else None,
        )
        return HTTPStatus.OK.value, {
            "status": "rolled_back", "target_curve_version": result.target_curve_version,
            "restored_state_version": result.restored_state_version, "restored_step": result.restored_step,
            "restored_weights": list(result.restored_weights), "restored_bias": result.restored_bias,
            "deactivated_checkpoints": result.deactivated_checkpoints,
            "deactivated_commits": result.deactivated_commits,
            "cleared_vetoed_banks": result.cleared_vetoed_banks,
            "commit_epoch": result.commit_epoch,
        }


def create_http_server(
    host: str = "127.0.0.1", port: int = 18485, app: H2ThermalApiApp | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to (host, port) wired to H2ThermalApiApp."""
    api_app = app or H2ThermalApiApp()

    class _RequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._send_json(*api_app.dispatch_request("GET", self.path))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON request body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST.value, {"error": "invalid_json", "detail": str(exc)})
                return
            self._send_json(*api_app.dispatch_request("POST", self.path, body=body))

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _RequestHandler)
    server.daemon_threads = True
    return server
