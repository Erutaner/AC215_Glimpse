"""All HTTP routes. Handlers are thin: validate, call a service, serialise."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from . import config, db as dbmod, schemas, serializers
from .services import chat as chatmod, library, query as querymod, search as searchmod, stats as statsmod, tools
from .services.context import AppContext

log = logging.getLogger("glimpse.api.routes")
router = APIRouter(prefix="/api/v1")


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx


# ---- health / library ---------------------------------------------------------------

@router.get("/library", response_model=schemas.LibrarySummary)
def library_summary(ctx: AppContext = Depends(get_ctx)):
    return library.summary(ctx)


@router.get("/library/overview")
def library_overview(ctx: AppContext = Depends(get_ctx)):
    return tools.overview(ctx)


@router.get("/ingest/status")
def ingest_status(ctx: AppContext = Depends(get_ctx)):
    pending = library.pending_files(ctx)
    last = ctx.db.fetch_one("SELECT * FROM ingest_runs ORDER BY id DESC LIMIT 1")
    return {"pending": len(pending), "pending_files": pending[:50], "last_run": last}


# ---- photos -------------------------------------------------------------------------

def _filter_from_query(
    year: int | None = None, month: int | None = None, country: str | None = None, city: str | None = None,
    place: str | None = None, camera: str | None = None, date_from: str | None = None, date_to: str | None = None,
    collection_id: str | None = None, event_id: str | None = None, dup_group_id: str | None = None,
    favorites: bool = False, include_screenshots: bool = False, screenshots_only: bool = False,
    deleted: bool = False, tag: str | None = None,
) -> dbmod.PhotoFilter:
    return dbmod.PhotoFilter(
        year=year, month=month, country=country, city=city, place=place, camera=camera, date_from=date_from, date_to=date_to,
        collection_id=collection_id, event_id=event_id, dup_group_id=dup_group_id, favorites_only=favorites,
        include_screenshots=include_screenshots or screenshots_only, screenshots_only=screenshots_only,
        deleted_only=deleted, include_deleted=deleted, tag=tag,
    )


@router.get("/photos", response_model=schemas.PhotoPage)
def list_photos(
    sort: str = Query("newest", pattern="^(newest|oldest|quality|random)$"),
    page: int = Query(1, ge=1), page_size: int = Query(60, ge=1, le=200), seed: str = "glimpse",
    flt: dbmod.PhotoFilter = Depends(_filter_from_query), ctx: AppContext = Depends(get_ctx),
):
    rows, total = dbmod.list_photos(ctx.db, flt, sort=sort, page=page, page_size=page_size, seed=seed)
    return schemas.PhotoPage(items=[serializers.photo(r) for r in rows], total=total, page=page, page_size=page_size)


@router.get("/photos/{photo_id}")
def get_photo(photo_id: str, ctx: AppContext = Depends(get_ctx)) -> dict[str, Any]:
    row = dbmod.get_photo(ctx.db, photo_id)
    if not row:
        raise HTTPException(404, "photo not found")
    photo = serializers.photo(row)
    neighbors = ctx.db.fetch_all(
        """(SELECT id, 'prev' AS dir FROM photos WHERE deleted_at IS NULL AND taken_at < %s ORDER BY taken_at DESC LIMIT 1)
           UNION ALL
           (SELECT id, 'next' AS dir FROM photos WHERE deleted_at IS NULL AND taken_at > %s ORDER BY taken_at ASC LIMIT 1)""",
        (row["taken_at"], row["taken_at"]),
    )
    group = None
    if row.get("dup_group_id"):
        g = ctx.db.fetch_one("SELECT * FROM dup_groups WHERE id = %s", (row["dup_group_id"],))
        if g:
            members = ctx.db.fetch_all(f"SELECT {dbmod.PHOTO_COLUMNS} {dbmod.PHOTO_FROM} WHERE p.dup_group_id = %s ORDER BY p.quality DESC NULLS LAST", (g["id"],))
            group = {"id": g["id"], "best_photo_id": g["best_photo_id"], "resolved": g["resolved_at"] is not None,
                     "method": g["method"], "photos": [serializers.photo(m) for m in members]}
    return {
        "photo": photo,
        "collections": library.collections_of_photo(ctx, photo_id),
        "duplicate_group": group,
        "prev_id": next((n["id"] for n in neighbors if n["dir"] == "prev"), None),
        "next_id": next((n["id"] for n in neighbors if n["dir"] == "next"), None),
    }


@router.get("/photos/{photo_id}/similar", response_model=list[schemas.SearchHit])
def similar_photos(photo_id: str, k: int = Query(12, ge=1, le=60), ctx: AppContext = Depends(get_ctx)):
    return searchmod.similar(ctx, photo_id, k)


@router.get("/photos/{photo_id}/thumb")
def photo_thumb(photo_id: str):
    path = config.THUMB_DIR / f"{photo_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/photos/{photo_id}/display")
def photo_display(photo_id: str):
    path = config.DISPLAY_DIR / f"{photo_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "no display image")
    return FileResponse(path, media_type="image/jpeg")


@router.delete("/photos/{photo_id}")
def delete_photo(photo_id: str, ctx: AppContext = Depends(get_ctx)):
    if not dbmod.get_photo(ctx.db, photo_id):
        raise HTTPException(404, "photo not found")
    library.delete_photo(ctx, photo_id)
    return {"ok": True}


@router.post("/photos/{photo_id}/restore")
def restore_photo(photo_id: str, ctx: AppContext = Depends(get_ctx)):
    library.restore_photo(ctx, photo_id)
    return {"ok": True}


@router.post("/photos/upload")
async def upload_photos(files: list[UploadFile] = File(...), ctx: AppContext = Depends(get_ctx)):
    saved = []
    for f in files[:50]:
        data = await f.read()
        if not data:
            continue
        saved.append(library.save_upload(f.filename or "photo.jpg", data))
    return {"queued": saved, "pending": library.pending_count(ctx)}


# ---- search / query / chat ----------------------------------------------------------

@router.post("/search", response_model=schemas.SearchResponse)
def search(req: schemas.SearchRequest, ctx: AppContext = Depends(get_ctx)):
    return searchmod.search(ctx, req)


@router.post("/search/image", response_model=list[schemas.SearchHit])
async def search_image(file: UploadFile = File(...), k: int = Query(24, ge=1, le=100), ctx: AppContext = Depends(get_ctx)):
    data = await file.read()
    try:
        return searchmod.search_by_image(ctx, data, file.filename or "query.jpg", k)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/query", response_model=schemas.QueryResponse)
def complex_query(req: schemas.QueryRequest, ctx: AppContext = Depends(get_ctx)):
    return querymod.run(ctx, req)


@router.post("/chat", response_model=schemas.ChatResponse)
def chat(req: schemas.ChatRequest, ctx: AppContext = Depends(get_ctx)):
    return chatmod.chat(ctx, req)


@router.get("/chat/{session_id}")
def chat_history(session_id: str, ctx: AppContext = Depends(get_ctx)):
    row = ctx.db.fetch_one("SELECT messages, updated_at FROM chat_sessions WHERE id = %s", (session_id,))
    if not row:
        raise HTTPException(404, "no such session")
    return {"session_id": session_id, "messages": row["messages"], "updated_at": row["updated_at"]}


@router.post("/tools/{name}")
def run_tool(name: str, args: dict[str, Any] | None = None, ctx: AppContext = Depends(get_ctx)):
    """Generic tool endpoint (used by the MCP server). Images are omitted."""
    if name not in {t.name for t in tools.TOOL_SPECS}:
        raise HTTPException(404, f"unknown tool {name}")
    result = tools.execute(ctx, name, args or {})
    return {"name": name, "result": result.data, "summary": result.summary}


@router.get("/tools")
def list_tools():
    return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools.TOOL_SPECS]


# ---- stats ---------------------------------------------------------------------------

@router.get("/stats", response_model=schemas.StatsResponse)
def get_stats(by: str = "year", limit: int = Query(50, ge=1, le=500), flt: dbmod.PhotoFilter = Depends(_filter_from_query), ctx: AppContext = Depends(get_ctx)):
    try:
        return statsmod.stats(ctx, by, flt, limit)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---- duplicates ----------------------------------------------------------------------

@router.get("/duplicates", response_model=list[schemas.DupGroup])
def duplicates(unresolved: bool = False, ctx: AppContext = Depends(get_ctx)):
    return library.duplicate_groups(ctx, only_unresolved=unresolved)


@router.post("/duplicates/{group_id}/resolve", response_model=schemas.DupGroup)
def resolve_duplicates(group_id: str, req: schemas.ResolveRequest, ctx: AppContext = Depends(get_ctx)):
    try:
        return library.resolve_group(ctx, group_id, req)
    except KeyError:
        raise HTTPException(404, "no such group")
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---- collections ---------------------------------------------------------------------

@router.get("/collections", response_model=list[schemas.Collection])
def collections(kind: str | None = Query(None, pattern="^(auto|manual)$"), ctx: AppContext = Depends(get_ctx)):
    return library.list_collections(ctx, kind)


@router.post("/collections", response_model=schemas.Collection, status_code=201)
def create_collection(req: schemas.CollectionCreate, ctx: AppContext = Depends(get_ctx)):
    return library.create_collection(ctx, req)


@router.get("/collections/{cid}", response_model=schemas.Collection)
def get_collection(cid: str, ctx: AppContext = Depends(get_ctx)):
    c = library.get_collection(ctx, cid)
    if not c:
        raise HTTPException(404, "no such collection")
    return c


@router.patch("/collections/{cid}", response_model=schemas.Collection)
def update_collection(cid: str, req: schemas.CollectionUpdate, ctx: AppContext = Depends(get_ctx)):
    c = library.update_collection(ctx, cid, req)
    if not c:
        raise HTTPException(404, "no such collection")
    return c


@router.delete("/collections/{cid}")
def delete_collection(cid: str, ctx: AppContext = Depends(get_ctx)):
    if not library.delete_collection(ctx, cid):
        raise HTTPException(404, "no such manual collection")
    return {"ok": True}


@router.post("/collections/{cid}/photos", response_model=schemas.Collection)
def add_photos(cid: str, req: schemas.PhotoIds, ctx: AppContext = Depends(get_ctx)):
    c = library.add_to_collection(ctx, cid, req.photo_ids)
    if not c:
        raise HTTPException(404, "no such collection")
    return c


@router.delete("/collections/{cid}/photos/{photo_id}", response_model=schemas.Collection)
def remove_photo(cid: str, photo_id: str, ctx: AppContext = Depends(get_ctx)):
    c = library.remove_from_collection(ctx, cid, photo_id)
    if not c:
        raise HTTPException(404, "no such collection")
    return c


# ---- favorites -------------------------------------------------------------------------

@router.put("/favorites/{photo_id}")
def favorite(photo_id: str, ctx: AppContext = Depends(get_ctx)):
    library.set_favorite(ctx, photo_id, True)
    return {"ok": True, "favorite": True}


@router.delete("/favorites/{photo_id}")
def unfavorite(photo_id: str, ctx: AppContext = Depends(get_ctx)):
    library.set_favorite(ctx, photo_id, False)
    return {"ok": True, "favorite": False}
