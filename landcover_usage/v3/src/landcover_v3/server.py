"""Local web tool: load a composite, draw a bbox, copy the v2 single-image predict command."""
from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import core

PAGE = (Path(__file__).parent / "page.html").read_bytes()
_cache: dict[str, bytes] = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(json.dumps(obj).encode(), "application/json", code)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self._send(PAGE, "text/html; charset=utf-8")
            elif url.path == "/api/list":
                self._json({"composites": core.list_composites(), "runs": core.list_runs(),
                            "refine_runs": core.list_refine_runs(),
                            "initial": self.server.initial})
            elif url.path == "/api/info":
                self._json(core.info(core.resolve_composite(q["path"])))
            elif url.path == "/preview.png":
                p = core.resolve_composite(q["path"])
                if str(p) not in _cache:
                    _cache[str(p)] = core.preview_png(p)
                self._send(_cache[str(p)], "image/png")
            elif url.path == "/api/command":
                if q.get("refine"):
                    core.resolve_refine_run(q["refine"])
                win = core.clamp_window([q["col"], q["row"], q["w"], q["h"]], int(q["width"]), int(q["height"]))
                self._json({"window": win, "command": core.build_command(
                    q["path"], q["run"], win, int(q["month"]) if q.get("month") else None,
                    q.get("confidence", "margin"), refine_run=q.get("refine") or None)})
            elif url.path == "/api/layers":
                self._json({"layers": core.list_layers(q["path"], q["refine"])})
            elif url.path == "/layer.png":
                self._send(core.layer_png(q["refine"], q["name"], q.get("kind", "proba")), "image/png")
            else:
                self._send(b"not found", "text/plain", 404)
        except (KeyError, ValueError, OSError) as e:
            self._json({"error": str(e)}, 400)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="landcover_v3", description=__doc__)
    ap.add_argument("composite", nargs="?", type=Path, help="composite .tif to open at start (optional)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.initial = core.rel(args.composite) if args.composite else None
    url = f"http://127.0.0.1:{args.port}/"
    print(f"bbox tool at {url}  (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
