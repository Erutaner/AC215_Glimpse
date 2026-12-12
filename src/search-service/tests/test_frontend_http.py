"""Exercise the PR's nginx search route against a live, six-photo FastAPI service."""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest
import uvicorn

from search_service.api import Engine, create_app

ROOT = Path(__file__).resolve().parents[3]
FRONTEND = ROOT / "src/frontend-app"
CHECK = ROOT / "tools/check_demo_search.py"


def wait_for_health(url):
    for _ in range(100):
        try:
            with urlopen(url + "/health", timeout=1) as response:
                if response.status == 200:
                    return
        except URLError:
            pass
        time.sleep(0.1)
    pytest.fail(f"{url}/health never became ready")


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") != "true" and os.getenv("GLIMPSE_HTTP_TEST") != "1",
    reason="Requires Linux Docker host networking. Set GLIMPSE_HTTP_TEST=1 to run locally.",
)
def test_frontend_search_http(encoder, small_index, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_DB", str(tmp_path / "feedback.sqlite3"))
    bundle = {"name": "ci-six", "model": {"name": "fake"}}
    app = create_app(loader=lambda: Engine(encoder, small_index, bundle))
    # Bind before starting the thread so a busy port cannot select a different service.
    with socket.create_server(("127.0.0.1", 8080)) as sock:
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        container = None
        try:
            wait_for_health("http://127.0.0.1:8080")
            # Keep the actual location and proxy rules. Expose only a loopback listener.
            config = (FRONTEND / "nginx.conf").read_text()
            assert "listen 80;" in config
            (tmp_path / "default.conf").write_text(
                config.replace("listen 80;", "listen 127.0.0.1:18080;")
            )
            container = subprocess.check_output([
                "docker", "run", "-d", "--network", "host",
                "--add-host", "search-service:127.0.0.1", "--add-host", "api-service:127.0.0.1",
                "-v", f"{tmp_path}/default.conf:/etc/nginx/conf.d/default.conf:ro",
                "-v", f"{FRONTEND}/search-proxy.inc:/etc/nginx/conf.d/search-proxy.inc:ro",
                "nginx:1.27-alpine",
            ], text=True).strip()
            base = "http://127.0.0.1:18080"
            wait_for_health(base)
            subprocess.run([sys.executable, str(CHECK), base, "--expect-index", "ci-six",
                            "--expect-count", "6"], check=True, timeout=30)
        finally:
            if container:
                subprocess.run(["docker", "logs", container], check=False)
                subprocess.run(["docker", "rm", "-f", container], check=False)
            server.should_exit = True
            thread.join(timeout=5)
