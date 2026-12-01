"""Integration tests for the HTTP API: real routers, serializers and library
service, with Postgres, Chroma, the embedding service and the LLM replaced by
in-memory fakes. No network, database or model is needed."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import config, schemas
from app.routers import router
from app.services import chat as chatmod
from app.services import query as querymod
from app.services import search as searchmod
from app.services import stats as statsmod
from app.services import tools as toolsmod
from app.services.context import AppContext

WHEN = datetime(2025, 5, 1, 9, 30, tzinfo=timezone.utc)


def photo_row(pid: str, group: str | None = None) -> dict:
    return {
        "id": pid, "filename": f"{pid}.jpg", "taken_at": WHEN, "year": 2025, "month": 5,
        "city": "Kyoto", "country": "Japan", "camera_make": "FUJIFILM", "camera_model": "X-T4",
        "exposure_time": 0.004, "tags": ["dog"], "tag_scores": [0.31], "dup_group_id": group,
        "favorite": False, "deleted_at": None, "artist": "Ann (Unsplash)", "is_screenshot": False,
        "quality": 0.8,
    }


GROUP = {"id": "g1", "best_photo_id": "p1", "size": 2, "method": "phash", "resolved_at": None}


def collection_row(cid: str) -> dict:
    return {"id": cid, "name": "Trip", "kind": "manual", "description": None, "cover_photo_id": "p1",
            "first_photo_id": "p2", "n": 2, "start_at": None, "end_at": None, "place": "Kyoto"}


class FakeConn:
    def __init__(self, db: "FakeDB"):
        self.db = db

    def execute(self, sql, params=None):
        self.db.executed.append((sql, params))
        return SimpleNamespace(rowcount=1)


class FakeDB:
    """Answers the queries the API sends, matched on distinctive SQL fragments."""

    def __init__(self):
        self.executed: list[tuple[str, object]] = []
        self.photos = {"p1": photo_row("p1", "g1"), "p2": photo_row("p2", "g1"), "p3": photo_row("p3")}

    @contextmanager
    def conn(self):
        yield FakeConn(self)

    def execute(self, sql, params=None) -> int:
        self.executed.append((sql, params))
        if sql.startswith("DELETE FROM collections") and params[0] == "missing":
            return 0
        return 1

    def fetch_one(self, sql, params=None):
        if sql.strip() == "SELECT 1":
            return {"?column?": 1}
        if "count(*) AS n" in sql:
            return {"n": len(self.photos)}
        if "AS screenshots" in sql:
            return {"photos": 3, "screenshots": 1, "deleted": 0, "rows": 4, "first": WHEN, "last": WHEN}
        if "WHERE p.id = %s" in sql:
            return self.photos.get(params[0])
        if "FROM photo_aliases" in sql:
            return {"n": 1}
        if "FROM favorites" in sql:
            return {"n": 1}
        if "kind='auto'" in sql:
            return {"n": 2, "auto": 1}
        if "SELECT * FROM dup_groups WHERE id" in sql:
            return GROUP if params[0] == "g1" else None
        if "FROM dup_groups" in sql:
            return {"n": 1, "open": 1}
        if "FROM ingest_runs" in sql:
            return {"id": 7, "started_at": WHEN, "files": 3}
        if "FROM chat_sessions" in sql:
            return {"messages": [{"role": "user", "content": "hi"}], "updated_at": WHEN} if params[0] == "s1" else None
        if "WHERE c.id = %s" in sql:
            return collection_row(params[0]) if str(params[0]).startswith("col-") else None
        return None

    def fetch_all(self, sql, params=None):
        if "SELECT rel_path FROM photos" in sql:
            return [{"rel_path": "known.jpg"}]
        if "'prev' AS dir" in sql:
            return [{"id": "p0", "dir": "prev"}, {"id": "p9", "dir": "next"}]
        if "FROM dup_groups g" in sql:
            return [GROUP]
        if "SELECT id FROM photos WHERE dup_group_id" in sql:
            return [{"id": "p1"}, {"id": "p2"}]
        if "p.dup_group_id = ANY" in sql or "WHERE p.dup_group_id = %s" in sql:
            return [self.photos["p1"], self.photos["p2"]]
        if "FROM collections c JOIN collection_photos" in sql:
            return [{"id": "col-1", "name": "Trip", "kind": "manual"}]
        if "FROM collections c" in sql:
            return [collection_row("col-1"), collection_row("col-2")]
        if "LIMIT %s OFFSET %s" in sql:
            return list(self.photos.values())
        return []


class FakeStore:
    def __init__(self):
        self.deleted_calls: list[tuple[list[str], bool]] = []

    def count(self) -> int:
        return 3

    def set_deleted(self, ids, deleted):
        self.deleted_calls.append((list(ids), deleted))


def fake_stats(ctx, by, flt, limit=50):
    if by == "bogus":
        raise ValueError("unknown grouping: bogus")
    return schemas.StatsResponse(by=by, rows=[schemas.StatRow(key="2025", label="2025", count=3)], total=3)


def fake_search(ctx, req):
    return schemas.SearchResponse(query=req.query, plan=None, results=[], total_candidates=0, took_ms=1.0, model="fake")


def fake_search_by_image(ctx, data, filename, k):
    if data == b"not an image":
        raise ValueError("cannot decode image")
    return []


def fake_query(ctx, req):
    return schemas.QueryResponse(question=req.question, plan=schemas.QueryPlan(), answer="3 photos", count=3, took_ms=1.0)


def fake_chat(ctx, req):
    return schemas.ChatResponse(session_id=req.session_id or "s-new", answer="hello", photos=[], tool_calls=[],
                                model="fake", took_ms=1.0)


@pytest.fixture
def ctx():
    return AppContext(db=FakeDB(), embed=SimpleNamespace(model_name="ViT-B-32/openai"), store=FakeStore(),
                      concepts=None, llm=SimpleNamespace(name="none"))


@pytest.fixture
def client(ctx, tmp_path, monkeypatch):
    library = tmp_path / "library"
    library.mkdir()
    (library / "known.jpg").write_bytes(b"x")
    (library / "new.png").write_bytes(b"x")
    (library / ".hidden.jpg").write_bytes(b"x")
    (library / "notes.txt").write_bytes(b"x")
    thumbs, display = tmp_path / "thumbs", tmp_path / "display"
    thumbs.mkdir()
    display.mkdir()
    (thumbs / "p1.jpg").write_bytes(b"\xff\xd8thumb")
    (display / "p1.jpg").write_bytes(b"\xff\xd8display")
    monkeypatch.setattr(config, "LIBRARY_DIR", library)
    monkeypatch.setattr(config, "UPLOAD_DIR", library / "uploads")
    monkeypatch.setattr(config, "THUMB_DIR", thumbs)
    monkeypatch.setattr(config, "DISPLAY_DIR", display)

    monkeypatch.setattr(statsmod, "stats", fake_stats)
    monkeypatch.setattr(searchmod, "search", fake_search)
    monkeypatch.setattr(searchmod, "search_by_image", fake_search_by_image)
    monkeypatch.setattr(searchmod, "similar", lambda ctx, pid, k: [])
    monkeypatch.setattr(querymod, "run", fake_query)
    monkeypatch.setattr(chatmod, "chat", fake_chat)
    monkeypatch.setattr(toolsmod, "TOOL_SPECS", [SimpleNamespace(name="count_photos", description="Count photos", parameters={})])
    monkeypatch.setattr(toolsmod, "execute", lambda ctx, name, args: SimpleNamespace(data={"n": 3, "args": args}, summary="3 photos"))
    monkeypatch.setattr(toolsmod, "overview", lambda ctx: {"photos": 3})

    app = FastAPI()
    app.include_router(router)
    app.state.ctx = ctx
    return TestClient(app)


# ---- library -----------------------------------------------------------------------

def test_library_summary_counts_files_and_pending(client):
    r = client.get("/api/v1/library")
    assert r.status_code == 200
    body = r.json()
    assert body["total_photos"] == 3 and body["total_files"] == 5
    assert body["pending_ingest"] == 1  # new.png only: known.jpg is ingested, hidden and .txt are ignored
    assert body["years"][0]["count"] == 3
    assert body["embed_model"] == "ViT-B-32/openai" and body["llm"] == "none"
    assert body["last_ingest"]["started_at"].startswith("2025-05-01")


def test_library_overview_and_ingest_status(client):
    assert client.get("/api/v1/library/overview").json() == {"photos": 3}
    status = client.get("/api/v1/ingest/status").json()
    assert status["pending"] == 1 and status["pending_files"] == ["new.png"]
    assert status["last_run"]["id"] == 7


# ---- photos ------------------------------------------------------------------------

def test_list_photos_serializes_rows(client):
    r = client.get("/api/v1/photos", params={"year": 2025, "country": "Japan", "sort": "quality", "page_size": 2})
    assert r.status_code == 200
    page = r.json()
    assert page["total"] == 3 and page["page_size"] == 2
    first = page["items"][0]
    assert first["camera"] == "Fujifilm X-T4"  # all-caps maker names are title-cased
    assert first["exposure"] == "1/250 s"
    assert first["attribution"] == "Ann · Unsplash"
    assert first["thumb_url"] == "/media/thumbs/p1.jpg"


def test_list_photos_rejects_unknown_sort(client):
    assert client.get("/api/v1/photos", params={"sort": "loudest"}).status_code == 422


def test_get_photo_with_duplicate_group_and_neighbors(client):
    body = client.get("/api/v1/photos/p1").json()
    assert body["photo"]["id"] == "p1"
    assert body["prev_id"] == "p0" and body["next_id"] == "p9"
    assert body["duplicate_group"]["best_photo_id"] == "p1"
    assert [p["id"] for p in body["duplicate_group"]["photos"]] == ["p1", "p2"]
    assert body["collections"][0]["id"] == "col-1"


def test_get_photo_without_group_and_missing_photo(client):
    assert client.get("/api/v1/photos/p3").json()["duplicate_group"] is None
    assert client.get("/api/v1/photos/missing").status_code == 404


def test_similar_photos(client):
    assert client.get("/api/v1/photos/p1/similar", params={"k": 5}).json() == []


def test_thumbnail_and_display_files(client):
    r = client.get("/api/v1/photos/p1/thumb")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content.startswith(b"\xff\xd8")
    assert client.get("/api/v1/photos/p1/display").status_code == 200
    assert client.get("/api/v1/photos/p2/thumb").status_code == 404
    assert client.get("/api/v1/photos/p2/display").status_code == 404


def test_delete_and_restore_photo_update_db_and_vectors(client, ctx):
    assert client.delete("/api/v1/photos/p1").json() == {"ok": True}
    assert client.post("/api/v1/photos/p1/restore").json() == {"ok": True}
    assert ctx.store.deleted_calls == [(["p1"], True), (["p1"], False)]
    assert any("deleted_at = now()" in sql for sql, _ in ctx.db.executed)
    assert client.delete("/api/v1/photos/missing").status_code == 404


def test_upload_saves_files_into_the_library_inbox(client):
    files = [("files", ("my trip!.JPG", b"jpeg-bytes", "image/jpeg")), ("files", ("empty.jpg", b"", "image/jpeg"))]
    body = client.post("/api/v1/photos/upload", files=files).json()
    assert len(body["queued"]) == 1
    rel = body["queued"][0]
    assert rel.startswith("uploads/") and rel.endswith("_my_trip_.jpg")
    assert (config.LIBRARY_DIR / rel).read_bytes() == b"jpeg-bytes"
    assert body["pending"] == 2  # new.png and the upload


# ---- search, query, chat, tools ----------------------------------------------------

def test_search_validates_and_delegates(client):
    r = client.post("/api/v1/search", json={"query": "a dog on a beach", "k": 5})
    assert r.status_code == 200 and r.json()["query"] == "a dog on a beach"
    assert client.post("/api/v1/search", json={"query": ""}).status_code == 422
    assert client.post("/api/v1/search", json={"query": "x", "k": 1000}).status_code == 422


def test_search_by_image(client):
    ok = client.post("/api/v1/search/image", files={"file": ("q.jpg", b"jpeg", "image/jpeg")})
    assert ok.status_code == 200 and ok.json() == []
    bad = client.post("/api/v1/search/image", files={"file": ("q.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 400 and "cannot decode" in bad.json()["detail"]


def test_query_and_chat(client):
    q = client.post("/api/v1/query", json={"question": "How many dog photos in 2025?"}).json()
    assert q["count"] == 3 and q["plan"]["intent"] == "search"
    c = client.post("/api/v1/chat", json={"message": "hi", "session_id": "s1"}).json()
    assert c["session_id"] == "s1" and c["answer"] == "hello"


def test_chat_history(client):
    assert client.get("/api/v1/chat/s1").json()["messages"][0]["content"] == "hi"
    assert client.get("/api/v1/chat/nope").status_code == 404


def test_tools_list_and_run(client):
    assert client.get("/api/v1/tools").json()[0]["name"] == "count_photos"
    r = client.post("/api/v1/tools/count_photos", json={"year": 2025}).json()
    assert r["summary"] == "3 photos" and r["result"]["args"] == {"year": 2025}
    assert client.post("/api/v1/tools/drop_tables").status_code == 404


def test_stats(client):
    body = client.get("/api/v1/stats", params={"by": "year", "favorites": True}).json()
    assert body["rows"][0]["count"] == 3
    assert client.get("/api/v1/stats", params={"by": "bogus"}).status_code == 400


# ---- duplicates ----------------------------------------------------------------------

def test_duplicate_groups(client):
    groups = client.get("/api/v1/duplicates", params={"unresolved": True}).json()
    assert groups[0]["id"] == "g1" and groups[0]["size"] == 2 and len(groups[0]["photos"]) == 2


def test_resolve_duplicates_keeps_one_and_deletes_the_rest(client, ctx):
    r = client.post("/api/v1/duplicates/g1/resolve", json={"keep": ["p1"], "delete": ["p2"]})
    assert r.status_code == 200 and r.json()["id"] == "g1"
    assert (["p2"], True) in ctx.store.deleted_calls and (["p1"], False) in ctx.store.deleted_calls
    assert any("resolved_at = now()" in sql for sql, _ in ctx.db.executed)


def test_resolve_duplicates_errors(client):
    assert client.post("/api/v1/duplicates/missing/resolve", json={"delete": ["p1"]}).status_code == 404
    all_gone = client.post("/api/v1/duplicates/g1/resolve", json={"delete": ["p1", "p2"]})
    assert all_gone.status_code == 400 and "keep at least one" in all_gone.json()["detail"]


# ---- collections and favorites ---------------------------------------------------------

def test_list_and_get_collections(client):
    cols = client.get("/api/v1/collections", params={"kind": "manual"}).json()
    assert [c["id"] for c in cols] == ["col-1", "col-2"]
    assert cols[0]["cover"]["id"] == "p1" and cols[0]["photo_count"] == 2
    assert client.get("/api/v1/collections").status_code == 200
    assert client.get("/api/v1/collections", params={"kind": "smart"}).status_code == 422
    assert client.get("/api/v1/collections/col-1").json()["name"] == "Trip"
    assert client.get("/api/v1/collections/missing").status_code == 404


def test_create_update_and_delete_collection(client, ctx):
    created = client.post("/api/v1/collections", json={"name": "  Kyoto  ", "photo_ids": ["p1", "p2"]})
    assert created.status_code == 201 and created.json()["id"].startswith("col-")
    inserts = [p for sql, p in ctx.db.executed if sql.startswith("INSERT INTO collections")]
    assert inserts and inserts[0][1] == "Kyoto"

    assert client.patch("/api/v1/collections/col-1", json={"name": "Osaka", "description": "food", "cover_photo_id": "p2"}).status_code == 200
    assert any(sql.startswith("UPDATE collections SET name = %s, description = %s, cover_photo_id = %s") for sql, _ in ctx.db.executed)
    assert client.patch("/api/v1/collections/missing", json={}).status_code == 404

    assert client.delete("/api/v1/collections/col-1").json() == {"ok": True}
    assert client.delete("/api/v1/collections/missing").status_code == 404


def test_add_and_remove_collection_photos(client):
    assert client.post("/api/v1/collections/col-1/photos", json={"photo_ids": ["p3"]}).status_code == 200
    assert client.post("/api/v1/collections/missing/photos", json={"photo_ids": ["p3"]}).status_code == 404
    assert client.delete("/api/v1/collections/col-1/photos/p3").status_code == 200
    assert client.delete("/api/v1/collections/missing/photos/p3").status_code == 404


def test_favorites(client, ctx):
    assert client.put("/api/v1/favorites/p1").json() == {"ok": True, "favorite": True}
    assert client.delete("/api/v1/favorites/p1").json() == {"ok": True, "favorite": False}
    sqls = [sql for sql, _ in ctx.db.executed]
    assert any(s.startswith("INSERT INTO favorites") for s in sqls) and any(s.startswith("DELETE FROM favorites") for s in sqls)


# ---- application entry point ----------------------------------------------------------------

def test_health_reports_starting_then_ok(ctx, monkeypatch):
    from app import main

    client = TestClient(main.app)
    monkeypatch.setattr(main.app.state, "ctx", None, raising=False)
    assert client.get("/health").json() == {"status": "starting"}
    monkeypatch.setattr(main.app.state, "ctx", ctx)
    assert client.get("/health").json() == {"status": "ok", "vectors": 3, "embed_model": "ViT-B-32/openai", "llm": "none"}
