"""Local-only frontend preview with the unchanged MS3 response; no service/model needed.

Run from the repository root: python tools/preview_frontend.py
This development server is outside the nginx public directory and is not shipped.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "src/frontend-app/public"
FIXTURE = ROOT / "docs/screenshots/ms3/search-api-live-20261114.json"
LOG = ROOT / "tmp/frontend-preview-requests.jsonl"
LOG_LOCK = Lock()
BANNER = b'<div role="note" style="padding:10px 20px;background:#fff1c9;color:#282111;font:14px sans-serif;text-align:center">Preview using the saved MS3 response (2026-11-14, k=3). Requests send k=10. Local stubs; no live search.</div>'


class PreviewHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_body(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Navigating away during a delayed preview request is expected.

    def send_json(self, status, body):
        self.send_body(status, json.dumps(body).encode())

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            html = (PUBLIC / "index.html").read_bytes().replace(b"<body>", b"<body>" + BANNER)
            return self.send_body(200, html, "text/html; charset=utf-8")
        if path == "/api/v1/library":
            return self.send_json(200, {
                "total_photos": 0, "favorites": 0, "screenshots": 0,
                "dup_groups_unresolved": 0, "auto_collections": 0, "pending_ingest": 0,
                "countries": [], "years": [], "cameras": [], "embed_model": "Preview stub",
            })
        if path == "/api/v1/collections":
            return self.send_json(200, [])
        if path == "/api/v1/photos":
            return self.send_json(200, {"items": [], "total": 0})
        if path.startswith("/api/") or path == "/broken-preview-image":
            return self.send_json(404, {"detail": "No local preview stub for this route"})
        return super().do_GET()

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except (ValueError, TypeError):
            return self.send_json(400, {"detail": "Invalid JSON"})
        with LOG_LOCK:
            with LOG.open("a", encoding="utf-8") as log:
                log.write(json.dumps({"method": "POST", "path": self.path,
                                      "content_type": self.headers.get("Content-Type"), "body": body}) + "\n")
        if self.path == "/api/v1/search":
            return self.send_json(200, {"results": [], "plan": None})
        if self.path != "/api/demo/search":
            return self.send_json(404, {"detail": "Unexpected preview route"})
        if body.get("k") != 10:
            return self.send_json(422, {"detail": "Demo client must send k=10"})
        scenario = str(body.get("query", "")).strip().lower()
        time.sleep(12 if scenario == "loading" else 0.3)
        if scenario == "failure":
            return self.send_json(503, {"detail": "Simulated demo service unavailable"})
        if scenario in ("empty", "missing caption", "broken image"):
            response = json.loads(FIXTURE.read_bytes())
            if scenario == "empty":
                response["results"] = []
            elif scenario == "missing caption":
                response["results"][0]["caption"] = ""
            else:
                response["results"][0]["image_url"] = "/broken-preview-image"
            return self.send_json(200, response)
        return self.send_body(200, FIXTURE.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(PreviewHandler, directory=str(PUBLIC)))
    print(f"Saved-MS3-response preview: http://127.0.0.1:{args.port}/", flush=True)
    print(f"POST request log: {LOG}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
