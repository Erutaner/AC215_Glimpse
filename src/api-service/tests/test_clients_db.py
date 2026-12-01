"""Unit tests for the backend clients: the embedding service client, the Chroma
vector store, the concept index and the Postgres helpers. External services
are replaced by httpx.MockTransport and small fakes."""

from __future__ import annotations

import json
from contextlib import contextmanager

import httpx
import numpy as np
import pytest

from app import clients
from app import db as dbmod

# ---- embedding service client ---------------------------------------------------------


def embed_handler(calls: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200, json={"model": "ViT-B-32", "pretrained": "openai"})
        if request.url.path == "/embed/text":
            texts = json.loads(request.content)["texts"]
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0] if "dog" in t else [0.0, 1.0] for t in texts]})
        if request.url.path == "/embed/image":
            if b"broken" in request.content:
                return httpx.Response(200, json={"errors": [{"error": "cannot decode image"}]})
            return httpx.Response(200, json={"items": [{"embedding": [0.6, 0.8]}]})
        return httpx.Response(404)

    return handler


@pytest.fixture
def embed():
    calls: list[str] = []
    client = clients.EmbedClient(base_url="http://embed.test")
    client.http = httpx.Client(base_url="http://embed.test", transport=httpx.MockTransport(embed_handler(calls)))
    client.calls = calls
    return client


def test_embed_client_waits_for_health_and_names_the_model(embed):
    assert embed.model_name == "unknown"
    assert embed.wait_ready(retries=1, delay=0) == {"model": "ViT-B-32", "pretrained": "openai"}
    assert embed.model_name == "ViT-B-32/openai"


def test_embed_client_gives_up_when_service_is_down():
    def down(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = clients.EmbedClient(base_url="http://embed.test")
    client.http = httpx.Client(base_url="http://embed.test", transport=httpx.MockTransport(down))
    with pytest.raises(RuntimeError, match="not ready"):
        client.wait_ready(retries=2, delay=0)


def test_embed_texts_and_cached_single_text(embed):
    vecs = embed.embed_texts(["a dog", "a beach"])
    assert vecs.shape == (2, 2) and vecs.dtype == np.float32
    assert embed.embed_text("a dog").tolist() == [1.0, 0.0]
    embed.embed_text("a dog")
    assert embed.calls.count("/embed/text") == 2  # second single-text call came from the cache


def test_embed_image_bytes(embed):
    assert embed.embed_image_bytes(b"jpeg").tolist() == pytest.approx([0.6, 0.8])
    with pytest.raises(ValueError, match="cannot decode"):
        embed.embed_image_bytes(b"broken")


# ---- concept index -----------------------------------------------------------------------


class FakeEmbed:
    VECS = {"dog": [1.0, 0.0], "beach": [0.8, 0.6], "sunset": [0.0, 1.0]}

    def embed_texts(self, texts):
        return np.asarray([self.VECS[t.split()[-1]] for t in texts], dtype=np.float32)


def test_concept_index_matches_tags_close_to_the_query():
    index = clients.ConceptIndex(FakeEmbed(), ["dog", "beach", "sunset"])
    q = np.asarray([1.0, 0.0], dtype=np.float32)
    assert index.matched(q, ["dog", "beach", "sunset", "unknown"]) == ["dog", "beach"]
    assert index.matched(q, []) == []
    assert index.matched(np.asarray([-1.0, 0.0], dtype=np.float32), ["dog"]) == []


# ---- vector store ------------------------------------------------------------------------


class FakeCollection:
    def __init__(self, stored=None):
        self.stored = stored if stored is not None else {"p1": [1.0, 0.0], "p2": [0.0, 1.0]}
        self.updates, self.upserts = [], []

    def count(self):
        return len(self.stored)

    def query(self, query_embeddings, n_results, where, include):
        ids = list(self.stored)[:n_results]
        return {"ids": [ids], "distances": [[0.1, 0.3][: len(ids)]]}

    def get(self, ids=None, where=None, include=None, limit=None, offset=0):
        if ids is not None:
            return {"ids": ids, "embeddings": [self.stored[i] for i in ids]}
        page = list(self.stored)[offset: offset + (limit or 1000)]
        return {"ids": page, "embeddings": [self.stored[i] for i in page]}

    def update(self, ids, metadatas):
        self.updates.append((ids, metadatas))

    def upsert(self, ids, embeddings, metadatas):
        self.upserts.append((ids, embeddings, metadatas))


def store_with(collection):
    store = object.__new__(clients.VectorStore)
    store.collection = collection
    return store


def test_vector_store_query_returns_cosine_similarity():
    store = store_with(FakeCollection())
    assert store.count() == 2
    hits = store.query(np.asarray([1.0, 0.0]), k=5, where={"deleted": {"$eq": False}})
    assert [h[0] for h in hits] == ["p1", "p2"]
    assert hits[0][1] == pytest.approx(0.9) and hits[1][1] == pytest.approx(0.7)


def test_vector_store_reads_vectors_by_id_and_by_filter():
    store = store_with(FakeCollection())
    vecs = store.get_vectors(["p1", "p2"])
    assert vecs["p2"].tolist() == [0.0, 1.0]
    ids, matrix = store.vectors_where(None)
    assert ids == ["p1", "p2"] and matrix.shape == (2, 2)
    empty_ids, empty = store_with(FakeCollection(stored={})).vectors_where({"year": {"$eq": 1999}})
    assert empty_ids == [] and empty.shape == (0, 512)


def test_vector_store_updates_metadata_and_upserts():
    col = FakeCollection()
    store = store_with(col)
    store.set_deleted([], True)
    store.set_deleted(["p1", "p2"], True)
    store.upsert("p3", np.asarray([0.5, 0.5]), {"year": 2025})
    assert col.updates == [(["p1", "p2"], [{"deleted": True}, {"deleted": True}])]
    assert col.upserts[0][0] == ["p3"] and col.upserts[0][2] == [{"year": 2025}]


def test_vector_store_connects_or_reports_chroma_unreachable(monkeypatch):
    class FakeHttpClient:
        def __init__(self, host, port):
            self.host, self.port = host, port

        def heartbeat(self):
            return 1

        def get_or_create_collection(self, name, metadata):
            assert metadata == {"hnsw:space": "cosine"}
            return FakeCollection()

    monkeypatch.setattr(clients.chromadb, "HttpClient", FakeHttpClient)
    assert clients.VectorStore(host="chroma", port=8001, name="photos").count() == 2

    def unreachable(host, port):
        raise ConnectionError("no route to host")

    monkeypatch.setattr(clients.chromadb, "HttpClient", unreachable)
    monkeypatch.setattr(clients.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="not reachable"):
        clients.VectorStore(host="chroma", port=8001, name="photos")


# ---- Postgres helpers ----------------------------------------------------------------------


class FakeCursor:
    def __init__(self, rows):
        self.rows, self.rowcount = rows, len(rows)

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakePool:
    def __init__(self, fail_open=False):
        self.fail_open, self.closed, self.sql = fail_open, False, []

    def open(self):
        if self.fail_open:
            raise OSError("connection refused")

    def close(self):
        self.closed = True

    @contextmanager
    def connection(self):
        pool = self

        class Conn:
            def execute(self, sql, params=None):
                pool.sql.append((sql, params))
                return FakeCursor([{"n": 1}])

        yield Conn()


def test_database_helpers_use_the_pool():
    db = dbmod.Database("postgresql://glimpse@localhost/glimpse")
    db.pool = FakePool()
    db.open(retries=1, delay=0)
    assert db.fetch_all("SELECT 1 AS n") == [{"n": 1}]
    assert db.fetch_one("SELECT 1 AS n") == {"n": 1}
    assert db.execute("UPDATE photos SET quality = 1") == 1
    db.close()
    assert db.pool.closed


def test_database_open_fails_after_retries():
    db = dbmod.Database("postgresql://glimpse@localhost/glimpse")
    db.pool = FakePool(fail_open=True)
    with pytest.raises(RuntimeError, match="could not connect"):
        db.open(retries=2, delay=0)


class RecordingDB:
    def __init__(self):
        self.calls = []

    def fetch_one(self, sql, params=None):
        self.calls.append((sql, params))
        return {"n": 4}

    def fetch_all(self, sql, params=None):
        self.calls.append((sql, params))
        return [{"id": "p1"}, {"id": "p2"}]


def test_list_photos_random_sort_pages_and_seeds():
    db = RecordingDB()
    rows, total = dbmod.list_photos(db, dbmod.PhotoFilter(camera="fuji"), sort="random", page=2, page_size=10, seed="abc")
    assert total == 4 and len(rows) == 2
    sql, params = db.calls[-1]
    assert "md5(p.id || %s)" in sql
    assert params[-3:] == ["abc", 10, 10]


def test_photos_by_ids_and_get_photo():
    db = RecordingDB()
    assert dbmod.photos_by_ids(db, []) == {}
    assert set(dbmod.photos_by_ids(db, ["p1", "p2"], include_deleted=False)) == {"p1", "p2"}
    assert "p.deleted_at IS NULL" in db.calls[-1][0]
    assert dbmod.get_photo(db, "p1") == {"n": 4}


def test_filter_covers_every_clause():
    f = dbmod.PhotoFilter(month=5, city="Kyoto", place="Gion", camera="X-T4", date_to="2025-06-01",
                          collection_id="col-1", event_id="e1", dup_group_id="g1", ids=["p1"], tag="dog",
                          screenshots_only=True, deleted_only=True)
    where, params = f.where()
    for clause in ("p.deleted_at IS NOT NULL", "p.is_screenshot", "p.month = %s", "p.city ILIKE %s", "p.place ILIKE %s",
                   "p.camera_model ILIKE %s", "p.taken_at < %s", "collection_id = %s", "p.event_id = %s",
                   "p.dup_group_id = %s", "p.id = ANY(%s)", "= ANY(p.tags)"):
        assert clause in where
    assert "%Gion%" in params and ["p1"] in params
    chroma = f.chroma_where()
    assert {"is_screenshot": {"$eq": True}} in chroma["$and"] and {"event_id": {"$eq": "e1"}} in chroma["$and"]
    assert dbmod.PhotoFilter(include_deleted=True, include_screenshots=True).chroma_where() is None
    assert dbmod.PhotoFilter(include_deleted=True).chroma_where() == {"is_screenshot": {"$eq": False}}
    with pytest.raises(ValueError):
        dbmod._epoch("last tuesday")
