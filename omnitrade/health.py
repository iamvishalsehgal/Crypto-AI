"""
Health-check HTTP server for Docker / orchestration probes.

Lightweight — uses only stdlib. Port 8000. Single-threaded,
started as a daemon thread so it never blocks shutdown.

Usage (programmatic):
    from omnitrade.health import start_health_server
    start_health_server()  # daemon, non-blocking
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, Optional


class _HealthHandler(BaseHTTPRequestHandler):
    """Respond to GET /health with JSON status."""

    status_provider: Optional[Callable[[], Dict[str, Any]]] = None

    def do_GET(self) -> None:
        if self.path == "/health" or self.path == "/":
            status = {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}
            if _HealthHandler.status_provider is not None:
                try:
                    status.update(_HealthHandler.status_provider())
                except Exception:
                    status["status"] = "degraded"
            body = json.dumps(status).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt: str, *args: Any) -> None:
        """Suppress default stderr logging."""
        pass


_server_instance: Optional[HTTPServer] = None


def start_health_server(
    port: int = 8000,
    status_provider: Optional[Callable[[], Dict[str, Any]]] = None,
) -> threading.Thread:
    """Start a daemon health-check HTTP server on *port*.

    Args:
        port: TCP port to bind. Default 8000.
        status_provider: Optional callable returning extra status keys.
            Called on every /health GET; exceptions → "degraded".

    Returns:
        The daemon thread (already started).
    """
    global _server_instance

    _HealthHandler.status_provider = status_provider

    _server_instance = HTTPServer(("0.0.0.0", port), _HealthHandler)
    thread = threading.Thread(target=_server_instance.serve_forever, daemon=True, name="health-server")
    thread.start()
    return thread


def stop_health_server() -> None:
    """Shut down the health server (idempotent)."""
    global _server_instance
    if _server_instance is not None:
        _server_instance.shutdown()
        _server_instance = None
