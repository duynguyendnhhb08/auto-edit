"""AutoEdit Studio entry point — portable EXE & local Python launcher."""
from __future__ import annotations

import argparse
import multiprocessing
import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from backend.server import app as fastapi_app
from backend.version import APP_VERSION


def _configure_stdio():
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _find_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def main():
    multiprocessing.freeze_support()
    _configure_stdio()

    parser = argparse.ArgumentParser(description=f"AutoEdit Studio v{APP_VERSION}")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args()

    port = _find_free_port(args.host, args.port)
    url = f"http://{args.host}:{port}"
    print("=" * 64)
    print(f"  AutoEdit Studio v{APP_VERSION}")
    print(f"  Web UI URL: {url}")
    print("  Keep this window open while using the app (Ctrl+C to stop).")
    print("=" * 64)

    if not args.no_browser:
        def _open():
            time.sleep(1.3)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(fastapi_app, host=args.host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
