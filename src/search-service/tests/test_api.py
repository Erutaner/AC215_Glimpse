"""API tests: the real FastAPI app and index, with the fake text encoder."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from search_service.api import Engine, create_app

BUNDLE = {"name": "test-index", "created": "2026-11-13T00:00:00Z",
          "model": {"name": "siglip-vit-b16", "dim": 64}, "photos_per_source": {"coco_karpathy5k": 3, "textcaps_val": 3},
          "index": {"type": "HNSW", "M": 8}, "stats": {"throughput": {"images_per_second": 1.0}}}


@pytest.fixture
def client(encoder, small_index, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_DB", str(tmp_path / "feedback.sqlite3"))
    app = create_app(loader=lambda: Engine(encoder=encoder, index=small_index, bundle=BUNDLE))
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_info_describes_model_and_index(client):
    body = client.get("/v1/info").json()
    assert body["model"]["name"] == "siglip-vit-b16"
    assert body["index"]["photos"] == 6 and body["index"]["dim"] == 64
    assert body["index"]["name"] == "test-index"


def test_post_search_ranks_the_matching_photo_first(client):
    r = client.post("/v1/search", json={"query": "a dog sleeping", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["caption"] == "a dog sleeping on a shoe rack"
    assert body["results"][0]["image_url"].startswith("https://")
    assert len(body["results"]) == 3 and body["k"] == 3
    assert body["photos_searched"] == 6 and body["model"] == "siglip-vit-b16"
    assert body["took"]["total_ms"] >= body["took"]["search_ms"]
    scores = [p["score"] for p in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_get_search_with_source_filter(client):
    r = client.get("/v1/search", params={"q": "a stop sign", "k": 2, "source": "textcaps_val"})
    assert r.status_code == 200
    results = r.json()["results"]
    assert results[0]["caption"] == "a stop sign at an intersection"
    assert all(p["source"] == "textcaps_val" for p in results)


@pytest.mark.parametrize("payload", [
    {"query": "", "k": 3},
    {"query": "dog", "k": 0},
    {"query": "dog", "k": 1000},
    {"query": "x" * 501},
    {"k": 3},
])
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/v1/search", json=payload).status_code == 422


def test_whitespace_query_is_rejected(client):
    assert client.post("/v1/search", json={"query": "   "}).status_code == 422


def test_openapi_documents_the_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/v1/info", "/v1/search", "/v1/feedback"} <= set(paths)
    assert {"get", "post"} <= set(paths["/v1/search"])


def test_each_search_writes_one_structured_log_entry(client, caplog):
    caplog.set_level(logging.INFO, logger="glimpse.search.api")
    client.post("/v1/search", json={"query": "two people surfing", "k": 2},
                headers={"X-Cloud-Trace-Context": "abc123/1;o=1"})
    entries = [r for r in caplog.records if getattr(r, "event", None) == "request"]
    assert len(entries) == 1
    e = entries[0]
    assert e.path == "/v1/search" and e.status == 200 and e.k == 2 and e.results == 2
    assert e.query == "two people surfing" and e.latency_ms > 0
    assert e.httpRequest["requestMethod"] == "POST"


def test_health_checks_are_not_logged(client, caplog):
    caplog.set_level(logging.INFO, logger="glimpse.search.api")
    client.get("/health")
    assert not [r for r in caplog.records if getattr(r, "event", None) == "request"]


def test_missing_index_uri_fails_fast(monkeypatch):
    monkeypatch.delenv("INDEX_URI", raising=False)
    with pytest.raises(RuntimeError, match="INDEX_URI"):
        with TestClient(create_app()):
            pass


def test_json_formatter_emits_cloud_logging_fields():
    from search_service.logs import JsonFormatter, trace_field

    record = logging.LogRecord("glimpse", logging.WARNING, __file__, 1, "slow %s", ("query",), None)
    record.latency_ms = 12.5
    entry = json.loads(JsonFormatter().format(record))
    assert entry["severity"] == "WARNING" and entry["message"] == "slow query" and entry["latency_ms"] == 12.5
    assert trace_field("t1/2;o=1", "p") == {"logging.googleapis.com/trace": "projects/p/traces/t1"}
    assert trace_field(None, "p") == {}


# ------------------------------------------------------- request ids (MS4)

def test_incoming_request_id_is_returned_and_logged(client, caplog):
    caplog.set_level(logging.INFO, logger="glimpse.search.api")
    r = client.post("/v1/search", json={"query": "a dog", "k": 2}, headers={"X-Request-ID": "demo-123"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "demo-123" and r.json()["request_id"] == "demo-123"
    entry = next(e for e in caplog.records if getattr(e, "event", None) == "request")
    assert entry.request_id == "demo-123"


def test_request_id_is_generated_when_missing_or_unsafe(client):
    generated = client.get("/v1/search", params={"q": "dog"}).headers["x-request-id"]
    assert len(generated) == 32
    unsafe = client.get("/v1/search", params={"q": "dog"}, headers={"X-Request-ID": "bad id\" with spaces"})
    assert unsafe.headers["x-request-id"] != "bad id\" with spaces" and len(unsafe.headers["x-request-id"]) == 32


def test_failed_request_keeps_its_request_id(client, caplog):
    caplog.set_level(logging.INFO, logger="glimpse.search.api")
    r = client.post("/v1/search", json={"query": "dog", "k": 0}, headers={"X-Request-ID": "bad-k-1"})
    assert r.status_code == 422 and r.headers["x-request-id"] == "bad-k-1"
    entry = next(e for e in caplog.records if getattr(e, "event", None) == "request")
    assert entry.request_id == "bad-k-1" and entry.status == 422 and entry.levelname == "WARNING"


# ---------------------------------------------------------- feedback (MS4)

VOTE = {"request_id": "demo-123", "query": "a dog", "image_id": "img1", "image_url": "https://example.org/1.jpg",
        "source": "coco_karpathy5k", "rank": 1, "vote": "up"}


def test_feedback_is_saved_with_the_index_and_read_back(client, caplog):
    caplog.set_level(logging.INFO, logger="glimpse.search.api")
    r = client.post("/v1/feedback", json=VOTE)
    assert r.status_code == 201
    saved = r.json()
    assert saved["id"] == 1 and saved["vote"] == "up" and saved["index_name"] == "test-index"
    assert saved["collection_version"] == "" and saved["created_at"].endswith("Z")
    client.post("/v1/feedback", json={**VOTE, "image_id": "img2", "rank": 2, "vote": "down", "request_id": "other"})

    listing = client.get("/v1/feedback", params={"limit": 10}).json()
    assert listing["count"] == 2 and listing["totals"] == {"up": 1, "down": 1}
    assert [f["image_id"] for f in listing["items"]] == ["img2", "img1"]  # newest first
    only = client.get("/v1/feedback", params={"request_id": "demo-123"}).json()
    assert only["count"] == 1 and only["items"][0]["query"] == "a dog"

    votes = [e for e in caplog.records if getattr(e, "event", None) == "feedback"]
    assert len(votes) == 2 and votes[0].search_request_id == "demo-123" and votes[0].vote == "up"


def test_feedback_records_the_collection_version_of_ms4_bundles(encoder, small_index, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_DB", str(tmp_path / "f.sqlite3"))
    bundle = {**BUNDLE, "name": "ms4-test", "collection": {"file": "collection.json", "version": "0f0bb5b3"}}
    with TestClient(create_app(loader=lambda: Engine(encoder=encoder, index=small_index, bundle=bundle))) as c:
        saved = c.post("/v1/feedback", json=VOTE).json()
    assert saved["index_name"] == "ms4-test" and saved["collection_version"] == "0f0bb5b3"


def test_feedback_survives_a_restart(encoder, small_index, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_DB", str(tmp_path / "f.sqlite3"))
    for _ in range(2):
        with TestClient(create_app(loader=lambda: Engine(encoder=encoder, index=small_index, bundle=BUNDLE))) as c:
            c.post("/v1/feedback", json=VOTE)
    with TestClient(create_app(loader=lambda: Engine(encoder=encoder, index=small_index, bundle=BUNDLE))) as c:
        assert c.get("/v1/feedback").json()["count"] == 2


@pytest.mark.parametrize("change", [
    {"vote": "maybe"},
    {"vote": None},
    {"request_id": ""},
    {"query": ""},
    {"image_id": ""},
    {"rank": 0},
    {"query": "x" * 501},
])
def test_invalid_feedback_is_rejected(client, change):
    assert client.post("/v1/feedback", json={**VOTE, **change}).status_code == 422
    assert client.get("/v1/feedback").json()["count"] == 0


def test_feedback_limit_is_validated(client):
    assert client.get("/v1/feedback", params={"limit": 0}).status_code == 422
    assert client.get("/v1/feedback", params={"limit": 501}).status_code == 422
