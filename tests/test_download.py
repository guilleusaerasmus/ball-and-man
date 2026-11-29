"""The downloader survives dropped connections: it retries, resumes with HTTP Range and never
accepts a truncated file. Uses a local HTTP server, no network."""

from __future__ import annotations

import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ballyouman.data import _fetch

BODY = bytes(range(256)) * 4000  # ~1 MB


def _serve(behaviour: dict):
    """Start a server whose handler follows ``behaviour``; returns (server, url, request log)."""
    log: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output clean
            pass

        def do_GET(self):
            n = len(log)
            rng = self.headers.get("Range")
            log.append({"range": rng})
            if self.path != "/file":
                self.send_error(404)
                return
            start = int(rng.split("=")[1].rstrip("-")) if rng and behaviour.get("ranges", True) else 0
            part = BODY[start:]
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(BODY) - 1}/{len(BODY)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            cut = behaviour.get("cut_first", 0)
            if n < cut:  # announce the full length, send a third of it, drop the connection
                self.wfile.write(part[: len(part) // 3])
                self.wfile.flush()
                self.connection.shutdown(2)
                return
            self.wfile.write(part)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", log


@pytest.mark.parametrize("cuts", [1, 3])
def test_resumes_after_dropped_connections(tmp_path, cuts):
    srv, url, log = _serve({"cut_first": cuts})
    try:
        dest = tmp_path / "f.bin"
        _fetch(f"{url}/file", dest, timeout=5, backoff=0)
        assert dest.read_bytes() == BODY
        assert not (tmp_path / "f.bin.part").exists()
        assert len(log) == cuts + 1
        assert log[0]["range"] is None and all(r["range"] for r in log[1:])  # later requests resume
    finally:
        srv.shutdown()


def test_restarts_when_server_ignores_range(tmp_path):
    srv, url, log = _serve({"cut_first": 1, "ranges": False})
    try:
        dest = tmp_path / "f.bin"
        _fetch(f"{url}/file", dest, timeout=5, backoff=0)
        assert dest.read_bytes() == BODY
    finally:
        srv.shutdown()


def test_gives_up_with_resumable_part_file(tmp_path):
    srv, url, _ = _serve({"cut_first": 99})
    try:
        dest = tmp_path / "f.bin"
        with pytest.raises(RuntimeError, match="resume"):
            _fetch(f"{url}/file", dest, timeout=5, retries=2, backoff=0)
        assert not dest.exists()  # a truncated file is never put in place
        assert (tmp_path / "f.bin.part").stat().st_size > 0
    finally:
        srv.shutdown()


def test_client_errors_are_not_retried(tmp_path):
    srv, url, log = _serve({})
    try:
        with pytest.raises(urllib.error.HTTPError):
            _fetch(f"{url}/missing", tmp_path / "x", timeout=5, backoff=0)
        assert len(log) == 1
    finally:
        srv.shutdown()
