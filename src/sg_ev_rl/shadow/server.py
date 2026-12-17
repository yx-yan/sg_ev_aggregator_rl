"""Local read-only server for the shadow demo page (stdlib only).

Serves the single page at `/` and the replay at `/api/replay.json`. There is no endpoint that
changes anything, and none that talks to a charger. Binds to 127.0.0.1 only.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).parent / "page.html"


def make_handler(replay_path: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep demo output clean
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/replay.json" and replay_path.exists():
                self._send(200, replay_path.read_bytes(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def make_server(replay_path: Path, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(Path(replay_path)))


def serve(replay_path: Path, port: int = 8765) -> None:
    server = make_server(replay_path, port)
    print(f"shadow demo page: http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the shadow-mode replay page")
    ap.add_argument("--replay", required=True, help="replay.json from experiments.shadow_replay")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    serve(Path(args.replay), args.port)


if __name__ == "__main__":
    main()
