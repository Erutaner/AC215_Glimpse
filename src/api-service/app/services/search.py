"""CLIP search: text -> vector -> ChromaDB nearest neighbours -> Postgres rows."""

from __future__ import annotations

import logging
import time

import numpy as np

from .. import config, db as dbmod, schemas, serializers
from .context import AppContext

log = logging.getLogger("glimpse.api.search")


def filters_to_photo_filter(f: schemas.Filters) -> dbmod.PhotoFilter:
    return dbmod.PhotoFilter(
        year=f.year, month=f.month, country=f.country, city=f.city, place=f.place, camera=f.camera,
        date_from=f.date_from, date_to=f.date_to, collection_id=f.collection_id, event_id=f.event_id,
        favorites_only=f.favorites_only, include_screenshots=f.include_screenshots,
        screenshots_only=f.screenshots_only, tag=f.tag,
    )


def query_vector(ctx: AppContext, prompts: list[str]) -> np.ndarray:
    vecs = np.stack([ctx.embed.embed_text(p) for p in prompts])
    v = vecs.mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def vector_search(ctx: AppContext, vec: np.ndarray, k: int, flt: dbmod.PhotoFilter,
                  exclude_ids: set[str] | None = None) -> tuple[list[schemas.SearchHit], int]:
    """Rank with Chroma, hydrate from Postgres, apply filters Chroma cannot."""
    n = min(config.MAX_K * config.OVERFETCH, max(k * config.OVERFETCH, 50))
    ranked = ctx.store.query(vec, n, flt.chroma_where())
    if exclude_ids:
        ranked = [(pid, s) for pid, s in ranked if pid not in exclude_ids]
    ids = [pid for pid, _ in ranked]
    if not ids:
        return [], 0
    rows = dbmod.photos_by_ids(ctx.db, ids, include_deleted=flt.include_deleted)
    if flt.needs_sql_postfilter():
        where, params = flt.where()
        keep = {r["id"] for r in ctx.db.fetch_all(f"SELECT p.id {dbmod.PHOTO_FROM} WHERE p.id = ANY(%s) AND {where}", [ids, *params])}
        rows = {pid: r for pid, r in rows.items() if pid in keep}
    hits: list[schemas.SearchHit] = []
    for pid, score in ranked:
        row = rows.get(pid)
        if row is None:
            continue
        hits.append(schemas.SearchHit(photo=serializers.photo(row), score=round(score, 4),
                                      matched_tags=ctx.concepts.matched(vec, list(row.get("tags") or []))))
        if len(hits) >= k:
            break
    return hits, len(rows)


def search(ctx: AppContext, req: schemas.SearchRequest) -> schemas.SearchResponse:
    from .planner import plan_search

    t0 = time.perf_counter()
    plan = plan_search(ctx, req.query, req.filters) if req.smart else None
    prompts = plan.prompts if plan and plan.prompts else [req.query]
    filters = plan.filters if plan else req.filters
    vec = query_vector(ctx, prompts)
    hits, total = vector_search(ctx, vec, req.k, filters_to_photo_filter(filters))
    # Planned filters can be too strict ("last summer" when the trip was the year before):
    # relax step by step and say so, instead of returning an empty page.
    if not hits and plan and plan.used_llm:
        for dropped, relaxed in _relaxations(filters, req.filters):
            hits, total = vector_search(ctx, vec, req.k, filters_to_photo_filter(relaxed))
            if hits:
                plan.filters = relaxed
                plan.rationale = f"No photos matched {dropped}; showing results without that filter."
                break
    return schemas.SearchResponse(
        query=req.query, plan=plan, results=hits, total_candidates=total,
        took_ms=round((time.perf_counter() - t0) * 1000, 1), model=ctx.embed.model_name,
    )


def _relaxations(planned: schemas.Filters, base: schemas.Filters):
    """Yield (what was dropped, relaxed filters): dates first, then place, then camera."""
    cur = planned.model_copy()
    if cur.date_from or cur.date_to:
        cur = cur.model_copy(update={"date_from": base.date_from, "date_to": base.date_to, "year": base.year, "month": base.month})
        yield "the time filter", cur
    if cur.country or cur.city or cur.place:
        cur = cur.model_copy(update={"country": base.country, "city": base.city, "place": base.place})
        yield "the place filter", cur
    if cur.camera:
        cur = cur.model_copy(update={"camera": base.camera})
        yield "the camera filter", cur


def similar(ctx: AppContext, photo_id: str, k: int = 12) -> list[schemas.SearchHit]:
    vecs = ctx.store.get_vectors([photo_id])
    if photo_id not in vecs:
        return []
    hits, _ = vector_search(ctx, vecs[photo_id], k, dbmod.PhotoFilter(include_screenshots=True), exclude_ids={photo_id})
    return hits


def search_by_image(ctx: AppContext, data: bytes, filename: str, k: int) -> list[schemas.SearchHit]:
    vec = ctx.embed.embed_image_bytes(data, filename)
    hits, _ = vector_search(ctx, vec, k, dbmod.PhotoFilter())
    return hits
