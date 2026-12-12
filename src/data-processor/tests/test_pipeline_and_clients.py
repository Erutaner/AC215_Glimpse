"""Tests for the processor's service clients (Postgres, ChromaDB, embedding service,
reverse geocoder), the ingestion pipeline and the main loop.

Nothing outside the process is needed: Postgres and Chroma are small fakes, the
embedding service is an httpx.MockTransport, the geocoder is a stand-in module."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
import numpy as np
import piexif
import psycopg
import pytest
from PIL import Image

from app import config, db, embed_client, geocode, pipeline, quality, vectorstore
from app import main as main_mod

T0 = datetime(2024, 5, 2, 14, 3, 9, tzinfo=timezone.utc)


# ---- a fake psycopg connection ------------------------------------------------------------


def norm(sql: str) -> str:
    return " ".join(sql.split())


class FakeCursor:
    def __init__(self, conn):
        self.conn, self.rows = conn, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.sql.append((norm(sql), params))
        self.rows = self.conn.answer(norm(sql), params)

    def executemany(self, sql, seq):
        self.conn.sql.append((norm(sql), list(seq)))

    def fetchall(self):
        return list(self.rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakeConn:
    def __init__(self, answers=None, fail_rollback=False):
        self.sql, self.commits, self.rollbacks = [], 0, 0
        self.answers = answers or {}
        self.fail_rollback = fail_rollback

    def cursor(self):
        return FakeCursor(self)

    def execute(self, sql, params=None):
        cur = FakeCursor(self)
        cur.execute(sql, params)
        return cur

    def commit(self):
        self.commits += 1

    def rollback(self):
        if self.fail_rollback:
            raise psycopg.OperationalError("connection lost")
        self.rollbacks += 1

    def answer(self, sql, params):
        for key, rows in self.answers.items():
            if key in sql:
                return rows(params) if callable(rows) else rows
        return []

    def ran(self, fragment):
        return [p for s, p in self.sql if fragment in s]


# ---- db -----------------------------------------------------------------------------------


def test_connect_retries_then_gives_up(monkeypatch):
    calls = []

    def flaky(url, row_factory, autocommit):
        calls.append(url)
        if len(calls) < 3:
            raise psycopg.OperationalError("not yet")
        return "conn"

    monkeypatch.setattr(db.psycopg, "connect", flaky)
    monkeypatch.setattr(db.time, "sleep", lambda s: None)
    assert db.connect(retries=5, delay=0) == "conn"
    assert len(calls) == 3

    def down(url, row_factory, autocommit):
        raise psycopg.OperationalError("refused")

    monkeypatch.setattr(db.psycopg, "connect", down)
    with pytest.raises(RuntimeError, match="could not connect"):
        db.connect(retries=2, delay=0)


def test_tx_commits_or_rolls_back():
    conn = FakeConn()
    with db.tx(conn) as cur:
        cur.execute("SELECT 1")
    assert conn.commits == 1 and conn.rollbacks == 0
    with pytest.raises(ValueError):
        with db.tx(conn):
            raise ValueError("boom")
    assert conn.rollbacks == 1


def test_queries_and_inserts():
    conn = FakeConn({
        "UNION ALL SELECT rel_path FROM photo_aliases": [{"rel_path": "a.jpg"}, {"rel_path": "b.jpg"}],
        "WHERE sha256 = %s": lambda params: [{"id": "p1"}] if params == ("sha-1",) else [],
        "ORDER BY taken_at NULLS LAST": [{"id": "p1"}],
        "RETURNING id": [{"id": 7}],
    })
    assert db.known_paths(conn) == {"a.jpg", "b.jpg"}
    assert db.photo_id_for_sha(conn, "sha-1") == "p1"
    assert db.photo_id_for_sha(conn, "sha-2") is None
    assert db.all_photos_for_grouping(conn) == [{"id": "p1"}]

    cur = conn.cursor()
    db.insert_alias(cur, "copy.jpg", "p1", "sha-1")
    db.insert_photo(cur, {"id": "p2", "rel_path": "b.jpg", "year": 2024})
    sql, params = conn.sql[-1]
    assert sql.startswith("INSERT INTO photos (id, rel_path, year)")
    assert "rel_path = EXCLUDED.rel_path" in sql and "id = EXCLUDED.id" not in sql
    assert params == ["p2", "b.jpg", 2024]

    assert db.start_run(conn, "initial", "clip", "md5") == 7
    db.finish_run(conn, 7, n_new=2, n_failed=0)
    sql, params = conn.sql[-1]
    assert "n_new = %s, n_failed = %s WHERE id = %s" in sql and params == [2, 0, 7]


# ---- embedding service client ---------------------------------------------------------------


def embed_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(200, json={"model": "ViT-B-32", "pretrained": "openai", "device": "cpu", "dim": 2})
    if request.url.path == "/embed/text":
        n = len(json.loads(request.content)["texts"])
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * n})
    if request.url.path == "/embed/image":
        return httpx.Response(200, json={
            "items": [{"name": "raw/library/a.jpg", "embedding": [0.6, 0.8], "aesthetic": 5.5}],
            "errors": [{"path": "raw/library/bad.jpg", "error": "cannot decode"}],
        })
    return httpx.Response(404)


def make_client(handler) -> embed_client.EmbedClient:
    client = embed_client.EmbedClient(base_url="http://embed.test")
    client.http = httpx.Client(base_url="http://embed.test", transport=httpx.MockTransport(handler))
    return client


def test_embed_client_calls(monkeypatch):
    client = make_client(embed_handler)
    assert client.wait_ready(retries=1, delay=0)["dim"] == 2
    assert client.model_name() == "ViT-B-32/openai"
    vecs = client.embed_texts(["a dog", "a beach"])
    assert vecs.shape == (2, 2) and vecs.dtype == np.float32
    items, errors = client.embed_paths(["raw/library/a.jpg", "raw/library/bad.jpg"])
    assert items[0].path == "raw/library/a.jpg" and items[0].aesthetic == 5.5
    assert items[0].vector.tolist() == pytest.approx([0.6, 0.8])
    assert errors[0]["error"] == "cannot decode"


def test_embed_client_not_ready(monkeypatch):
    def down(request):
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(embed_client.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="not ready"):
        make_client(down).wait_ready(retries=2, delay=0)
    starting = make_client(lambda request: httpx.Response(503))
    with pytest.raises(RuntimeError):
        starting.wait_ready(retries=2, delay=0)


# ---- vector store -------------------------------------------------------------------------


class FakeCollection:
    def __init__(self, n=2, empty_pages=False):
        self.n, self.empty_pages = n, empty_pages
        self.upserts, self.updates = [], []

    def count(self):
        return self.n

    def upsert(self, ids, embeddings, metadatas):
        self.upserts.append((ids, embeddings, metadatas))

    def update(self, ids, metadatas):
        self.updates.append((ids, metadatas))

    def get(self, include, limit, offset):
        if self.empty_pages:
            return {"ids": [], "embeddings": []}
        ids = [f"p{i}" for i in range(offset, min(self.n, offset + limit))]
        return {"ids": ids, "embeddings": [[float(i), 1.0] for i in range(len(ids))]}


def store_with(collection) -> vectorstore.VectorStore:
    store = object.__new__(vectorstore.VectorStore)
    store.collection = collection
    return store


def test_vector_store_connects(monkeypatch):
    class Client:
        def __init__(self, host, port):
            pass

        def heartbeat(self):
            return 1

        def get_or_create_collection(self, name, metadata):
            assert metadata == {"hnsw:space": "cosine"}
            return FakeCollection()

    monkeypatch.setattr(vectorstore.chromadb, "HttpClient", Client)
    assert vectorstore.VectorStore(host="chroma", port=8000, name="photos").collection.count() == 2

    def unreachable(host, port):
        raise ConnectionError("no route")

    monkeypatch.setattr(vectorstore.chromadb, "HttpClient", unreachable)
    monkeypatch.setattr(vectorstore.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="not reachable"):
        vectorstore.VectorStore(host="chroma", port=8000, name="photos")


def test_vector_store_writes_clean_metadata_in_batches():
    col = FakeCollection()
    store = store_with(col)
    assert vectorstore.VectorStore.clean_metadata({"a": 1, "b": None, "c": [1], "d": "x"}) == {"a": 1, "d": "x"}
    store.upsert([], np.zeros((0, 2)), [])
    store.update_metadata([], [])
    assert not col.upserts and not col.updates
    store.upsert(["p1"], np.asarray([[0.5, 0.5]]), [{"year": 2024, "city": None}])
    assert col.upserts == [(["p1"], [[0.5, 0.5]], [{"year": 2024}])]
    ids = [f"p{i}" for i in range(1001)]
    store.update_metadata(ids, [{"dup_group": ""}] * 1001)
    assert [len(u[0]) for u in col.updates] == [500, 500, 1]


def test_vector_store_reads_all_vectors():
    ids, vecs = store_with(FakeCollection(n=0)).all_vectors()
    assert ids == [] and vecs.shape == (0, 1)
    ids, vecs = store_with(FakeCollection(n=3)).all_vectors()
    assert ids == ["p0", "p1", "p2"] and vecs.shape == (3, 2)
    ids, vecs = store_with(FakeCollection(n=5, empty_pages=True)).all_vectors()
    assert ids == [] and vecs.shape == (0, 1)


# ---- reverse geocoding -----------------------------------------------------------------------


@pytest.fixture
def fake_geocoder(monkeypatch):
    hits = {
        (40.7128, -74.006): {"name": "New York City", "admin1": "New York", "cc": "US"},
        (48.8566, 2.3522): {"name": "Paris", "admin1": "Île-de-France", "cc": "FR"},
        (0.0, 0.0): {"name": "", "admin1": "", "cc": "XX"},
        (1.0, 1.0): {"name": "", "admin1": "", "cc": "JP"},
    }
    module = types.ModuleType("reverse_geocoder")
    module.search = lambda coords, mode: [hits[coords]]
    monkeypatch.setitem(sys.modules, "reverse_geocoder", module)
    geocode.reverse.cache_clear()
    yield
    geocode.reverse.cache_clear()


def test_reverse_geocode_labels(fake_geocoder):
    assert geocode.reverse(40.7128, -74.006).label == "New York City, New York"
    paris = geocode.reverse(48.8566, 2.3522)
    assert (paris.city, paris.country, paris.label) == ("Paris", "France", "Paris, France")
    assert geocode.reverse(0.0, 0.0).label == "XX"
    assert geocode.reverse(1.0, 1.0).label == "Japan"


# ---- discovery and data version ---------------------------------------------------------------


def test_discover_skips_hidden_and_non_images(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / ".git").mkdir()
    for name in ("a.jpg", "sub/b.PNG", ".hidden.jpg", ".git/x.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert pipeline.discover(tmp_path) == ["a.jpg", "sub/b.PNG"]


def test_data_version(tmp_path, monkeypatch):
    dvc = tmp_path / "library.dvc"
    monkeypatch.setattr(config, "DVC_FILE", dvc)
    assert pipeline.data_version() is None
    dvc.write_text("outs:\n- md5: abc123.dir\n  path: library\n")
    assert pipeline.data_version() == "abc123.dir"
    dvc.write_text("outs:\n- path: library\n")
    assert pipeline.data_version() is None


# ---- prepare: everything before the model -----------------------------------------------------


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = tmp_path / "raw" / "library"
    lib.mkdir(parents=True)
    monkeypatch.setattr(config, "LIBRARY_DIR", lib)
    monkeypatch.setattr(config, "THUMB_DIR", tmp_path / "derived" / "thumbs")
    monkeypatch.setattr(config, "DISPLAY_DIR", tmp_path / "derived" / "display")
    return lib


def noise_jpeg(path, seed=0, exif=None):
    rng = np.random.default_rng(seed)
    img = Image.fromarray((rng.random((60, 80, 3)) * 255).astype("uint8"))
    if exif is None:
        img.save(path, "JPEG")
    else:
        img.save(path, "JPEG", exif=exif)


def gps_exif(date=b"2024:05:02 14:03:09"):
    return piexif.dump({
        "0th": {piexif.ImageIFD.Make: b"Apple", piexif.ImageIFD.Model: b"iPhone 16 Pro"},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: date},
        "GPS": {piexif.GPSIFD.GPSLatitudeRef: b"N", piexif.GPSIFD.GPSLatitude: ((48, 1), (51, 1), (237600, 10000)),
                piexif.GPSIFD.GPSLongitudeRef: b"E", piexif.GPSIFD.GPSLongitude: ((2, 1), (21, 1), (79200, 10000))},
    })


def test_prepare_without_exif_uses_file_time(library):
    noise_jpeg(library / "a.jpg")
    conn = FakeConn()
    prepared = pipeline.prepare("a.jpg", conn)
    row = prepared.row
    sha = hashlib.sha256((library / "a.jpg").read_bytes()).hexdigest()
    assert row["id"] == sha[:12] and row["sha256"] == sha
    assert (row["width"], row["height"], row["format"]) == (80, 60, "JPEG")
    assert row["taken_at_source"] == "file_mtime" and row["place"] is None
    assert len(row["phash"]) == 16
    assert (config.THUMB_DIR / f"{row['id']}.jpg").exists()
    assert (config.DISPLAY_DIR / f"{row['id']}.jpg").exists()


def test_prepare_with_exif_and_gps(library, monkeypatch):
    noise_jpeg(library / "paris.jpg", seed=1, exif=gps_exif())
    monkeypatch.setattr(pipeline.geocode, "reverse",
                        lambda lat, lon: geocode.Place("Paris", "Île-de-France", "France", "Paris, France"))
    row = pipeline.prepare("paris.jpg", FakeConn()).row
    assert row["taken_at_source"] == "exif"
    assert row["taken_at"].year == 2024 and row["taken_at"].tzinfo is not None
    assert row["camera_model"] == "iPhone 16 Pro" and row["place"] == "Paris, France"
    assert abs(row["lat"] - 48.8566) < 1e-3


def test_prepare_returns_existing_id_for_exact_copy(library):
    noise_jpeg(library / "copy.jpg")
    conn = FakeConn({"WHERE sha256 = %s": [{"id": "already-here"}]})
    assert pipeline.prepare("copy.jpg", conn) == "already-here"


# ---- Processor with fake services --------------------------------------------------------------


class FakeEmbed:
    def __init__(self):
        self.requests = []

    def model_name(self):
        return "fake/1"

    def embed_texts(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_paths(self, rels):
        self.requests.append(rels)
        ok = [r for r in rels if "bad" not in r]
        items = [embed_client.ImageEmbedding(r, np.asarray([1.0, 0.0], dtype=np.float32), 5.0) for r in ok]
        errors = [{"path": r, "error": "cannot decode"} for r in rels if "bad" in r]
        return items, errors


class FakeStore:
    def __init__(self, ids=()):
        self.ids = list(ids)
        self.upserts, self.updates = [], []

    def upsert(self, ids, vecs, metas):
        self.upserts.append((ids, metas))

    def update_metadata(self, ids, metas):
        self.updates.append((ids, metas))

    def all_vectors(self):
        return self.ids, np.ones((len(self.ids), 2), dtype=np.float32)


def prepared_for(rel, sha, screenshot=False):
    row = {"id": sha[:12], "rel_path": rel, "sha256": sha, "width": 80, "height": 60, "camera_make": None,
           "camera_model": None, "is_screenshot": screenshot, "year": 2024, "month": 5, "taken_at": T0,
           "country": "France", "city": "Paris", "place": "Paris, France"}
    return pipeline.Prepared(rel, row, quality_signals())


def quality_signals():
    return quality.measure(Image.new("RGB", (40, 30), (120, 80, 60)))


@pytest.fixture
def processor(monkeypatch, library):
    monkeypatch.setattr(pipeline.concepts, "tag", lambda vecs, cv: [(["dog"], {"dog": 0.3}, 0.1)] * len(vecs))
    monkeypatch.setattr(pipeline, "data_version", lambda: "v1")
    conn = FakeConn({"RETURNING id": [{"id": 1}]})
    return pipeline.Processor(conn, FakeEmbed(), FakeStore())


def test_ingest_counts_new_aliases_and_failures(processor, library, monkeypatch):
    (library / "dup.jpg").write_bytes(b"same bytes as an existing photo")
    outcomes = {
        "a.jpg": prepared_for("a.jpg", "a" * 64),
        "a_copy.jpg": prepared_for("a_copy.jpg", "a" * 64),
        "b.jpg": prepared_for("b.jpg", "b" * 64, screenshot=True),
        "bad.jpg": prepared_for("bad.jpg", "c" * 64),
        "dup.jpg": "existing-id",
        "none.jpg": None,
    }

    def fake_prepare(rel, conn):
        if rel == "boom.jpg":
            raise ValueError("truncated file")
        return outcomes[rel]

    monkeypatch.setattr(pipeline, "prepare", fake_prepare)
    rels = ["a.jpg", "a_copy.jpg", "b.jpg", "bad.jpg", "dup.jpg", "none.jpg", "boom.jpg"]
    counts = processor.ingest(rels, "initial")
    assert counts == {"n_scanned": 7, "n_new": 2, "n_aliases": 2, "n_failed": 3}

    store = processor.store
    assert store.upserts[0][0] == ["a" * 12, "b" * 12]
    assert store.upserts[0][1][0]["city"] == "Paris" and store.upserts[0][1][0]["deleted"] is False
    conn = processor.conn
    assert len(conn.ran("INSERT INTO photos")) == 2
    assert len(conn.ran("INSERT INTO photo_aliases")) == 2
    assert conn.ran("UPDATE ingest_runs SET finished_at") == [[7, 2, 2, 3, 1]]


def test_embed_and_store_when_every_embedding_fails(processor):
    counts = {"n_failed": 0, "n_new": 0}
    processor._embed_and_store([prepared_for("bad1.jpg", "d" * 64), prepared_for("bad2.jpg", "e" * 64)], counts)
    assert counts == {"n_failed": 2, "n_new": 0}
    assert processor.store.upserts == []


def test_repair_missing_vectors(processor):
    rows = [{"id": f"p{i}", "rel_path": f"{'bad' if i == 3 else 'ok'}{i}.jpg", "year": 2024, "month": 5,
             "taken_at": T0, "country": None, "city": None, "place": None, "camera_model": None,
             "is_screenshot": False, "dup_group_id": None, "event_id": None} for i in (1, 2, 3)]
    processor.conn.answers["FROM photos WHERE deleted_at IS NULL"] = rows
    processor.store.ids = ["p1"]
    assert processor.repair_missing_vectors() == 2
    assert processor.store.upserts == [(["p2"], [processor._metadata(rows[1])])]

    processor.store.ids = ["p1", "p2", "p3"]
    assert processor.repair_missing_vectors() == 0


@dataclass
class Group:
    id: str
    best: str
    members: list
    methods: set = field(default_factory=lambda: {"phash", "clip"})


@dataclass
class Event:
    id: str
    name: str
    cover: str
    photo_ids: list
    start: datetime = T0
    end: datetime = T0
    place: str = "Paris"


def test_regroup_rewrites_groups_events_and_vector_metadata(processor, monkeypatch):
    monkeypatch.setattr(pipeline, "find_duplicate_groups", lambda photos, ids, vecs: [Group("g1", "p1", ["p1", "p2"])])
    monkeypatch.setattr(pipeline, "find_events", lambda photos: [
        Event("e1", "Paris, May 2024", "p1", ["p1", "p2", "p3", "p4", "p5"]),
        Event("e2", "One afternoon", "p6", ["p6"]),
    ])
    conn = processor.conn
    conn.answers.update({
        "ORDER BY taken_at NULLS LAST": [{"id": f"p{i}"} for i in range(1, 7)],
        "SELECT id, resolved_at FROM dup_groups": [{"id": "g1", "resolved_at": None}],
        "SELECT id FROM collections WHERE kind = 'auto'": [{"id": "old-trip"}, {"id": "e1"}],
    })
    processor.store.ids = ["p1", "p2", "p3"]
    processor.regroup()

    assert conn.ran("INSERT INTO dup_groups")[0] == ("g1", "p1", 2, "clip+phash", None)
    assert len(conn.ran("INSERT INTO collections")) == 1
    assert conn.ran("DELETE FROM collections WHERE id = ANY") == [(["old-trip"],)]
    ids, metas = processor.store.updates[0]
    assert ids == ["p1", "p2", "p3"]
    assert metas[0] == {"dup_group": "g1", "event_id": "e1"} and metas[2] == {"dup_group": "", "event_id": "e1"}


# ---- the main loop -------------------------------------------------------------------------------


class StopLoop(BaseException):
    pass


class FakeProcessor:
    instances = []

    def __init__(self, conn, embed, store, repaired=0):
        self.conn, self.model_name = conn, "fake/1"
        self.ingested, self.regrouped = [], 0
        self.repaired = repaired
        FakeProcessor.instances.append(self)

    def repair_missing_vectors(self):
        return self.repaired

    def ingest(self, new, mode):
        self.ingested.append((new, mode))
        return {"n_new": len(new)}

    def regroup(self):
        self.regrouped += 1


@pytest.fixture
def main_env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(config, "INITIAL_DONE_MARKER", tmp_path / "initial_done")
    monkeypatch.setattr(main_mod, "EmbedClient", lambda: types.SimpleNamespace(wait_ready=lambda: {}))
    monkeypatch.setattr(main_mod, "VectorStore", lambda: object())
    monkeypatch.setattr(main_mod, "data_version", lambda: "v1")
    FakeProcessor.instances = []
    return tmp_path


def stop_after(n):
    calls = {"n": 0}

    def sleep(seconds):
        calls["n"] += 1
        if calls["n"] >= n:
            raise StopLoop

    return sleep


def test_main_ingests_new_files_then_watches(main_env, monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr(main_mod.db, "connect", lambda: conn)
    monkeypatch.setattr(main_mod, "Processor", FakeProcessor)
    monkeypatch.setattr(main_mod, "discover", lambda root: ["a.jpg", "b.jpg"])
    monkeypatch.setattr(main_mod.db, "known_paths", lambda c: {"a.jpg"})
    monkeypatch.setattr(main_mod.time, "sleep", stop_after(2))
    with pytest.raises(StopLoop):
        main_mod.main()
    proc = FakeProcessor.instances[0]
    assert proc.ingested == [(["b.jpg"], "initial"), (["b.jpg"], "watch")]
    assert proc.regrouped == 2
    assert config.INITIAL_DONE_MARKER.exists() and config.LIBRARY_DIR.is_dir()


def test_main_records_an_empty_initial_run_and_repairs(main_env, monkeypatch):
    conn = FakeConn()
    runs = []
    monkeypatch.setattr(main_mod.db, "connect", lambda: conn)
    monkeypatch.setattr(main_mod, "Processor", lambda c, e, s: FakeProcessor(c, e, s, repaired=3))
    monkeypatch.setattr(main_mod, "discover", lambda root: ["a.jpg"])
    monkeypatch.setattr(main_mod.db, "known_paths", lambda c: {"a.jpg"})
    monkeypatch.setattr(main_mod.db, "start_run", lambda c, mode, model, version: runs.append((mode, version)) or 9)
    monkeypatch.setattr(main_mod.db, "finish_run", lambda c, run_id, **counts: runs.append((run_id, counts)))
    monkeypatch.setattr(main_mod.time, "sleep", stop_after(1))
    with pytest.raises(StopLoop):
        main_mod.main()
    assert runs == [("initial", "v1"), (9, {"n_scanned": 1, "n_new": 0, "n_aliases": 0, "n_failed": 0})]
    assert FakeProcessor.instances[0].regrouped == 1


def test_main_recovers_from_errors_and_reconnects(main_env, monkeypatch):
    first, second = FakeConn(fail_rollback=True), FakeConn()
    conns = [first, second]
    monkeypatch.setattr(main_mod.db, "connect", lambda: conns.pop(0))
    monkeypatch.setattr(main_mod, "Processor", FakeProcessor)

    def broken(root):
        raise OSError("disk not mounted")

    monkeypatch.setattr(main_mod, "discover", broken)
    monkeypatch.setattr(main_mod.time, "sleep", stop_after(1))
    with pytest.raises(StopLoop):
        main_mod.main()
    assert FakeProcessor.instances[0].conn is second
