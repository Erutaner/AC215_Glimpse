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
def client(encoder, small_index):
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
    assert {"/health", "/v1/info", "/v1/search"} <= set(paths)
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
