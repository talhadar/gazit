"""``python -m landcover_ui`` -- start the local server (127.0.0.1 unless --host says otherwise)."""
from __future__ import annotations

import argparse
import sys


def _use_system_certs() -> None:
    """Trust the OS certificate store (needed behind TLS-inspecting corporate networks)."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass


def main(argv: list[str] | None = None) -> int:
    _use_system_certs()
    ap = argparse.ArgumentParser(prog="landcover_ui", description="Local web UI for AOI composites and classification")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1, this machine only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = ap.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("The UI dependencies are not installed. Run:  uv sync --group ui", file=sys.stderr)
        return 2
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: binding to {args.host}: anyone who can reach this machine can start jobs and read files.",
              file=sys.stderr)
    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.2, webbrowser.open, [f"http://{args.host}:{args.port}/"]).start()
    uvicorn.run("landcover_ui.app:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
