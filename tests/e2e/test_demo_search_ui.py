"""System test: a search typed into the real web UI shows the expected photos.

Starts the local preview server (tools/preview_frontend.py), which serves the
unchanged frontend from src/frontend-app/public and answers the demo search
with the committed MS3 service response. Chromium is then driven like a user:
choose the collection, type a description, press Enter, read the results.

Run from the repository root:
    uvx --from playwright==1.49.1 playwright install chromium
    uv run --no-project --with pytest==8.3.4 --with playwright==1.49.1 pytest tests/e2e
"""

from __future__ import annotations

import base64
import json
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "docs/screenshots/ms3/search-api-live-20261114.json").read_text(encoding="utf-8"))
ARTIFACTS = ROOT / "tmp/e2e"
# A 1x1 PNG served in place of the photos, so the test does not depend on the bucket.
PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def base_url():
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, str(ROOT / "tools/preview_frontend.py"), "--port", str(port)], cwd=ROOT)
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("preview server exited during startup")
            try:
                urllib.request.urlopen(url + "/", timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("preview server did not start within 10 s")
        yield url
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        chromium = p.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser, base_url, request):
    context = browser.new_context(base_url=base_url, locale="en-US", viewport={"width": 1280, "height": 900})
    page = context.new_page()
    page.route(re.compile(r"^https://storage\.googleapis\.com/.*\.jpg$"),
               lambda route: route.fulfill(status=200, content_type="image/png", body=PIXEL))
    yield page
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{request.node.name}.png"), full_page=True)
    context.close()


def demo_search_request(req) -> bool:
    return req.method == "POST" and req.url.endswith("/api/demo/search")


def test_search_typed_in_the_ui_shows_the_expected_photos_in_order(page: Page):
    page.goto("/")
    page.select_option("#searchCollection", "demo")
    page.fill("#q", FIXTURE["query"])
    with page.expect_request(demo_search_request) as sent:
        page.press("#q", "Enter")
    assert sent.value.post_data_json == {"query": FIXTURE["query"], "k": 10}
    expect(page).to_have_url(re.compile(r"collection=demo"))

    cards = page.locator("article.demo-card")
    expect(cards).to_have_count(len(FIXTURE["results"]))
    for card, result in zip(cards.all(), FIXTURE["results"]):
        expect(card).to_contain_text(f"#{result['rank']}")
        expect(card).to_contain_text(f"Similarity {result['score']:.5f}")
        expect(card).to_contain_text(result["caption"])
        expect(card.locator("img")).to_have_attribute("src", result["image_url"])

    status = page.locator("p.count[role=status]")
    expect(status).to_contain_text(f"{len(FIXTURE['results'])} result")
    expect(status).to_contain_text(f"{FIXTURE['photos_searched']:,} photos in collection")
    expect(page.locator(".demo-image-error")).to_have_count(0)


def test_service_failure_is_shown_instead_of_results(page: Page):
    page.goto("/#/search?q=failure&collection=demo")
    expect(page.locator(".demo-grid [role=alert]")).to_contain_text("503")
    expect(page.locator("article.demo-card")).to_have_count(0)


def test_no_matches_shows_an_empty_state(page: Page):
    page.goto("/#/search?q=empty&collection=demo")
    expect(page.locator(".demo-grid")).to_contain_text("No matching photos")
    expect(page.locator("article.demo-card")).to_have_count(0)


def test_personal_library_search_keeps_its_own_api(page: Page):
    page.goto("/")
    page.fill("#q", "a dog on a beach")
    with page.expect_request(lambda r: r.method == "POST" and r.url.endswith("/api/v1/search")) as sent:
        page.press("#q", "Enter")
    assert sent.value.post_data_json["query"] == "a dog on a beach"
    expect(page.locator("article.demo-card")).to_have_count(0)
