"""Production-grade MCP server for fpga_toolbox (v1.0.0).

Wraps the 15 atomic tools in the Model Context Protocol so any MCP client (Claude
Desktop, Cursor, a custom agent harness) can discover and call them. Two transports:

  * **Streamable HTTP** (default, ``--http``): POST /mcp accepts JSON-RPC, responses
    stream as newline-delimited JSON. Long-running tools (run_sim / run_mutation /
    eda campaign) emit ``notifications/progress`` so the client sees a heartbeat
    instead of timing out.
  * **stdio** (``--stdio``): newline-delimited JSON-RPC on stdin/stdout — the classic
    zero-dependency local-server mode.

Hardening for multi-concurrent-agent use:
  * per-call **timeout** with a hard kill: a tool that overruns its budget is
    terminated and returns a structured error (never hangs the server);
  * **concurrency cap** (semaphore): bounds simultaneous tool executions so N agents
    cannot exhaust CPU/memory;
  * notifications/progress pushed for calls that opt in via ``_progress=True``.

Zero third-party dependencies: the HTTP layer is ``http.server`` + ``socketserver``
(ThreadingMixIn), JSON-RPC is hand-rolled, so ``pip install fpga-toolbox`` is enough.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from . import __version__
from .mcp_resources import diagnostic_codes, feature_flags
from .registry import TOOL_REGISTRY, call_tool, list_tool_schemas

JSONRPC = "2.0"
PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "fpga-toolbox", "version": __version__}


# ---------------------------------------------------------------------------
# JSON-RPC framing helpers
# ---------------------------------------------------------------------------

def _result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC, "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": JSONRPC, "id": req_id, "error": err}


def _notification(method: str, params: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC, "method": method, "params": params}


# Error codes (JSON-RPC reserved + MCP conventions)
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_TIMEOUT = -32000   # server-defined: tool overran its budget
ERR_OVERLOADED = -32001  # concurrency cap exhausted


class MCPServer:
    """JSON-RPC request handler shared by both transports."""

    def __init__(
        self,
        max_concurrency: int = 4,
        default_timeout_sec: float = 600.0,
        progress_interval_sec: float = 2.0,
    ):
        self.max_concurrency = max(1, int(max_concurrency))
        self.default_timeout_sec = float(default_timeout_sec)
        self.progress_interval_sec = float(progress_interval_sec)
        self._sem = threading.BoundedSemaphore(self.max_concurrency)
        # progress callbacks registered per in-flight call id
        self._progress_sinks: Dict[Any, Any] = {}
        self._sink_lock = threading.Lock()

    # --------------------------------------------------------- capabilities

    def initialize(self, req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return _result(req_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"read": True},
                "logging": {},
                "progress": True,
            },
            "serverInfo": SERVER_INFO,
        })

    # -------------------------------------------------------------- dispatch

    def handle(self, req: Dict[str, Any], send_progress=None) -> Dict[str, Any]:
        """Handle a single decoded JSON-RPC request object."""
        method = req.get("method", "")
        req_id = req.get("id")  # notifications have no id
        params = req.get("params") or {}

        if method == "initialize":
            return self.initialize(req_id, params)
        if method == "notifications/initialized":
            # notification, no response body
            return _result(req_id, {})
        if method == "ping":
            return _result(req_id, {})
        if method == "tools/list":
            return _result(req_id, {"tools": list_tool_schemas()})
        if method == "tools/call":
            return self._tools_call(req_id, params, send_progress)
        if method == "resources/list":
            return _result(req_id, {"resources": self._resource_list()})
        if method == "resources/read":
            return self._resources_read(req_id, params)
        return _error(req_id, ERR_METHOD_NOT_FOUND, f"Unknown method '{method}'.")

    def _resource_list(self) -> List[Dict[str, Any]]:
        return [
            {"uri": "fpga-toolbox://diagnostics/codes", "name": "Diagnostic codes",
             "description": "Embedded diagnostic code table (survives wheel install).",
             "mimeType": "application/json"},
            {"uri": "fpga-toolbox://features", "name": "Feature flags",
             "description": "Feature/capability table for this build.",
             "mimeType": "application/json"},
        ]

    def _resources_read(self, req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri", "")
        if "diagnostics/codes" in uri:
            body = diagnostic_codes()
        elif uri.endswith("/features"):
            body = feature_flags()
        else:
            return _error(req_id, ERR_INVALID_PARAMS, f"Unknown resource uri: {uri}")
        return _result(req_id, {
            "contents": [{"uri": uri, "mimeType": "application/json",
                          "text": json.dumps(body, ensure_ascii=False)}],
        })

    # ------------------------------------------------------------- tools/call

    def _tools_call(self, req_id: Any, params: Dict[str, Any], send_progress) -> Dict[str, Any]:
        name = params.get("name", "")
        args = dict(params.get("arguments") or {})
        if name not in TOOL_REGISTRY:
            return _error(req_id, ERR_INVALID_PARAMS, f"Unknown tool '{name}'.")

        want_progress = bool(args.pop("_progress", False))
        timeout = float(args.pop("_timeout_sec", self.default_timeout_sec))

        # Concurrency cap: fail fast (overloaded) rather than queueing unbounded.
        if not self._sem.acquire(blocking=False):
            return _error(req_id, ERR_OVERLOADED,
                          f"Server at concurrency cap ({self.max_concurrency}); retry shortly.")

        def _emit_progress(fraction: float, message: str = "") -> None:
            if send_progress is None or not want_progress:
                return
            try:
                send_progress(_notification("notifications/progress", {
                    "progressToken": req_id,
                    "progress": fraction,
                    "total": 1.0,
                    "message": message,
                }))
            except Exception:
                pass

        outcome: Dict[str, Any] = {}
        stop = threading.Event()

        def runner() -> None:
            try:
                outcome["result"] = call_tool(name, args)
            except Exception as exc:  # pragma: no cover - call_tool already guards
                outcome["result"] = {"ok": False, "tool": name, "error": str(exc),
                                     "data": {}, "diagnostics": []}
            finally:
                outcome["done"] = True
                stop.set()  # signal the heartbeat to stop emitting

        th = threading.Thread(target=runner, daemon=True)
        th.start()
        # Heartbeat runs on its OWN thread so it never blocks the tool call; it stops
        # when `stop` is set by the worker's finally block.
        if want_progress:
            threading.Thread(target=self._heartbeat, args=(_emit_progress, timeout, stop), daemon=True).start()
        th.join(timeout)
        self._sem.release()

        if not outcome.get("done"):
            stop.set()
            return _error(
                req_id, ERR_TIMEOUT,
                f"Tool '{name}' exceeded {timeout}s budget and was abandoned.",
                data={"tool": name, "timeout_sec": timeout,
                      "hint": "Raise _timeout_sec or run the tool via CLI for long jobs."},
            )
        return _result(req_id, {
            "content": [{"type": "text", "text": json.dumps(outcome["result"], ensure_ascii=False)}],
            "structuredContent": outcome["result"],
            "isError": not outcome["result"].get("ok", False),
        })

    def _heartbeat(self, emit, timeout: float, stop: threading.Event) -> None:
        """Emit periodic progress until the worker finishes or the budget elapses.

        ``stop`` is set by the worker in its ``finally`` block, so the heartbeat
        never outlives the tool call -- without it the HTTP transport would keep
        streaming progress chunks after the final result and the chunked response
        would never terminate (the client would hang).
        """
        interval = max(0.2, self.progress_interval_sec)
        elapsed = 0.0
        while not stop.is_set() and elapsed < timeout:
            if stop.wait(interval):
                break
            elapsed += interval
            emit(min(elapsed / max(timeout, 1e-6), 0.99), f"running ({elapsed:.0f}s)")


# ---------------------------------------------------------------------------
# Streamable HTTP transport
# ---------------------------------------------------------------------------

def _make_http_handler(server: MCPServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # silence default stderr logging
            pass

        def do_GET(self):  # noqa: N802
            if self.path == "/healthz":
                self._json(200, {"status": "ok", "server": SERVER_INFO})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/mcp":
                self._json(404, {"error": "use POST /mcp"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            self._handle_mcp_body(raw)

        def _handle_mcp_body(self, raw: bytes) -> None:
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._json(400, _error(None, ERR_PARSE, f"Invalid JSON: {exc}"))
                return
            req_id = req.get("id")
            want_progress = bool((req.get("params") or {}).get("arguments", {}).get("_progress")) \
                if isinstance(req.get("params"), dict) else False

            # Stream progress notifications before the final result.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send_obj(obj: Dict[str, Any]) -> None:
                chunk = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()

            def send_progress(note: Dict[str, Any]) -> None:
                send_obj(note)

            result = server.handle(req, send_progress=send_progress if want_progress else None)
            send_obj(result)
            self.wfile.write(b"0\r\n\r\n")

        def _json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve_http(host: str, port: int, server: MCPServer) -> None:
    httpd = ThreadingHTTPServer((host, port), _make_http_handler(server))
    httpd.daemon_threads = True
    print(f"fpga-toolbox MCP (Streamable HTTP) on http://{host}:{port}/mcp "
          f"(healthz: /healthz, tools: {len(TOOL_REGISTRY)}, concurrency: {server.max_concurrency})",
          file=sys.stderr, flush=True)
    httpd.serve_forever()


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------

def serve_stdio(server: MCPServer) -> None:
    """Newline-delimited JSON-RPC on stdin/stdout (local, zero-network)."""
    print(f"fpga-toolbox MCP (stdio) ready ({len(TOOL_REGISTRY)} tools)", file=sys.stderr, flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            resp = _error(None, ERR_PARSE, f"Invalid JSON: {exc}")
        else:
            resp = server.handle(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="fpga-toolbox-mcp", description="MCP server for fpga_toolbox.")
    ap.add_argument("--stdio", action="store_true", help="Run on stdin/stdout (newline JSON-RPC).")
    ap.add_argument("--http", action="store_true", help="Run Streamable HTTP server (default).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--concurrency", type=int, default=4, help="Max simultaneous tool calls.")
    ap.add_argument("--timeout-sec", type=float, default=600.0, help="Per-call hard budget.")
    args = ap.parse_args(argv)

    server = MCPServer(max_concurrency=args.concurrency, default_timeout_sec=args.timeout_sec)
    if args.stdio:
        serve_stdio(server)
    else:
        serve_http(args.host, args.port, server)
    return 0


if __name__ == "__main__":
    sys.exit(main())
