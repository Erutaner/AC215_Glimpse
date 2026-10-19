"""Library tools shared by the chat assistant (function calling) and the MCP
server. One implementation, two front doors."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .. import config, db as dbmod, schemas, serializers
from ..llm.base import ToolImage, ToolResult, ToolSpec, json_schema_object
from . import search as searchmod, stats as statsmod
from .context import AppContext

log = logging.getLogger("glimpse.api.tools")

FILTER_PROPS = {
    "date_from": {"type": "string", "description": "ISO date, inclusive (e.g. 2025-01-01)"},
    "date_to": {"type": "string", "description": "ISO date, exclusive"},
    "country": {"type": "string", "description": "Exact country name as it appears in the library"},
    "city": {"type": "string", "description": "Exact city name as it appears in the library"},
    "place": {"type": "string", "description": "Free-text place word matched against city/region/country"},
    "camera": {"type": "string", "description": "Camera make or model substring, e.g. 'iPhone'"},
}

TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        "library_overview",
        "Overview of the whole photo library: how many photos, the date range, top places, cameras, collections. Call this first when you need orientation.",
        json_schema_object({}),
    ),
    ToolSpec(
        "search_photos",
        "Find photos by describing what they show (CLIP visual search), optionally restricted by date, place or camera. Returns the best matches with ids, dates, places and tags.",
        json_schema_object({"query": {"type": "string", "description": "Visual description, e.g. 'a dog on a beach'"},
                            "k": {"type": "integer", "description": "How many results (default 8, max 30)"}, **FILTER_PROPS}, ["query"]),
    ),
    ToolSpec(
        "count_photos",
        "Count photos. With `concept` (a visual description such as 'a dog') it counts photos that show that concept using CLIP similarity and reports confident vs uncertain matches; without it, it counts by metadata only.",
        json_schema_object({"concept": {"type": "string"}, **FILTER_PROPS,
                            "include_screenshots": {"type": "boolean", "description": "Include screenshots (default false)"}}),
    ),
    ToolSpec(
        "photo_stats",
        "Break the library down by a dimension and return counts per group.",
        json_schema_object({"by": {"type": "string", "enum": ["year", "month", "month_of_year", "country", "city", "camera", "weekday", "hour", "tag"]},
                            **FILTER_PROPS}, ["by"]),
    ),
    ToolSpec(
        "get_photo",
        "Full details of one photo by id: date, place, camera settings, detected concepts, duplicate group, collections.",
        json_schema_object({"photo_id": {"type": "string"}}, ["photo_id"]),
    ),
    ToolSpec(
        "list_collections",
        "List collections (automatic trips/events and the user's own albums) with counts and date ranges.",
        json_schema_object({}),
    ),
    ToolSpec(
        "list_photos",
        "List photos by metadata only (newest first), e.g. everything from a trip or a month. Use search_photos when visual content matters.",
        json_schema_object({"k": {"type": "integer"}, "sort": {"type": "string", "enum": ["newest", "oldest", "quality"]},
                            "collection_id": {"type": "string"}, **FILTER_PROPS}),
    ),
]


def _flt(args: dict[str, Any]) -> dbmod.PhotoFilter:
    return dbmod.PhotoFilter(
        date_from=args.get("date_from") or None, date_to=args.get("date_to") or None,
        country=args.get("country") or None, city=args.get("city") or None, place=args.get("place") or None,
        camera=args.get("camera") or None, collection_id=args.get("collection_id") or None,
        include_screenshots=bool(args.get("include_screenshots", False)),
    )


def _brief(p: schemas.Photo, score: float | None = None) -> dict[str, Any]:
    d = {
        "id": p.id, "taken_at": p.taken_at.isoformat() if p.taken_at else None, "place": p.place, "country": p.country,
        "camera": p.camera, "tags": p.tags[:5], "is_screenshot": p.is_screenshot,
    }
    if score is not None:
        d["score"] = score
    if p.dup_group_id:
        d["duplicate_group"] = p.dup_group_id
    return d


def _thumb(photo_id: str) -> bytes | None:
    path = config.THUMB_DIR / f"{photo_id}.jpg"
    try:
        return path.read_bytes()
    except OSError:
        return None


def _images(photos: list[schemas.Photo], limit: int) -> list[ToolImage]:
    out: list[ToolImage] = []
    for p in photos[:limit]:
        data = _thumb(p.id)
        if data:
            when = p.taken_at.strftime("%b %d, %Y") if p.taken_at else "unknown date"
            out.append(ToolImage(data, "image/jpeg", f"photo {p.id} ({when}, {p.place or 'unknown place'})"))
    return out


def concept_count(ctx: AppContext, concept: str, flt: dbmod.PhotoFilter) -> dict[str, Any]:
    """Score every candidate against the concept prompt; report two bands."""
    where = flt.chroma_where()
    ids, vecs = ctx.store.vectors_where(where)
    if flt.needs_sql_postfilter() and ids:
        sql_where, params = flt.where()
        keep = {r["id"] for r in ctx.db.fetch_all(f"SELECT p.id {dbmod.PHOTO_FROM} WHERE p.id = ANY(%s) AND {sql_where}", [ids, *params])}
        mask = np.array([i in keep for i in ids])
        ids, vecs = [i for i, m in zip(ids, mask) if m], vecs[mask] if len(ids) else vecs
    if not ids:
        return {"count": 0, "confident": 0, "uncertain": 0, "candidates": 0, "sample_ids": [], "method": "clip-zero-shot"}
    text = concept if concept.lower().startswith("a photo of") else config.CONCEPT_PROMPT_TEMPLATE.format(concept)
    q = ctx.embed.embed_text(text)
    sims = vecs @ q
    confident = int((sims >= config.CONCEPT_CONFIDENT).sum())
    uncertain = int(((sims >= config.CONCEPT_UNCERTAIN) & (sims < config.CONCEPT_CONFIDENT)).sum())
    order = np.argsort(-sims)
    sample = [ids[i] for i in order[: min(12, confident + uncertain)]]
    return {"count": confident + uncertain, "confident": confident, "uncertain": uncertain, "candidates": len(ids),
            "sample_ids": sample, "method": "clip-zero-shot", "thresholds": [config.CONCEPT_UNCERTAIN, config.CONCEPT_CONFIDENT]}


def overview(ctx: AppContext) -> dict[str, Any]:
    base = dbmod.PhotoFilter()
    where, params = base.where()
    row = ctx.db.fetch_one(f"SELECT count(*) n, min(taken_at) a, max(taken_at) b {dbmod.PHOTO_FROM} WHERE {where}", params)
    countries = statsmod.stats(ctx, "country", base, limit=8).rows
    cities = statsmod.stats(ctx, "city", base, limit=10).rows
    cameras = statsmod.stats(ctx, "camera", base, limit=5).rows
    years = statsmod.stats(ctx, "year", base, limit=10).rows
    cols = ctx.db.fetch_one("SELECT count(*) FILTER (WHERE kind='auto') auto, count(*) FILTER (WHERE kind='manual') manual FROM collections")
    shots = ctx.db.fetch_one("SELECT count(*) n FROM photos WHERE is_screenshot AND deleted_at IS NULL")["n"]
    dups = ctx.db.fetch_one("SELECT count(*) n, count(*) FILTER (WHERE resolved_at IS NULL) open FROM dup_groups")
    return {
        "photos": row["n"], "screenshots": shots, "first_photo": row["a"].isoformat() if row["a"] else None,
        "last_photo": row["b"].isoformat() if row["b"] else None,
        "by_year": [{"year": r.label, "count": r.count} for r in years],
        "top_countries": [{"country": r.label, "count": r.count} for r in countries],
        "top_places": [{"place": r.label, "count": r.count} for r in cities],
        "cameras": [{"camera": r.label, "count": r.count} for r in cameras],
        "collections": {"auto": cols["auto"], "manual": cols["manual"]},
        "duplicate_groups": {"total": dups["n"], "unreviewed": dups["open"]},
    }


def execute(ctx: AppContext, name: str, args: dict[str, Any]) -> ToolResult:
    args = {k: v for k, v in (args or {}).items() if v not in (None, "")}
    if name == "library_overview":
        data = overview(ctx)
        return ToolResult(data, [], f"{data['photos']} photos, {data['first_photo'][:10] if data['first_photo'] else '?'} → {data['last_photo'][:10] if data['last_photo'] else '?'}")
    if name == "search_photos":
        k = max(1, min(int(args.get("k", 8)), 30))
        vec = searchmod.query_vector(ctx, [str(args["query"])])
        hits, total = searchmod.vector_search(ctx, vec, k, _flt(args))
        photos = [h.photo for h in hits]
        return ToolResult({"results": [_brief(h.photo, h.score) for h in hits], "shown": len(hits), "candidates": total},
                          _images(photos, config.CHAT_IMAGE_LIMIT), f"{len(hits)} results for “{args['query']}”")
    if name == "count_photos":
        flt = _flt(args)
        concept = (args.get("concept") or "").strip()
        if concept:
            data = concept_count(ctx, concept, flt)
            rows = dbmod.photos_by_ids(ctx.db, data["sample_ids"])
            photos = [serializers.photo(rows[i]) for i in data["sample_ids"] if i in rows]
            data["samples"] = [_brief(p) for p in photos]
            return ToolResult(data, _images(photos, 4), f"{data['confident']} confident + {data['uncertain']} uncertain photos of “{concept}”")
        n = statsmod.count(ctx, flt)
        return ToolResult({"count": n, "method": "metadata"}, [], f"{n} photos match the filters")
    if name == "photo_stats":
        res = statsmod.stats(ctx, str(args.get("by", "year")), _flt(args))
        return ToolResult({"by": res.by, "rows": [r.model_dump() for r in res.rows], "total": res.total}, [], f"{len(res.rows)} groups by {res.by}")
    if name == "get_photo":
        row = dbmod.get_photo(ctx.db, str(args["photo_id"]))
        if not row:
            return ToolResult({"error": "no such photo"}, [], "photo not found")
        p = serializers.photo(row)
        cols = ctx.db.fetch_all("SELECT c.id, c.name, c.kind FROM collections c JOIN collection_photos cp ON cp.collection_id = c.id WHERE cp.photo_id = %s", (p.id,))
        data = p.model_dump(mode="json")
        data["collections"] = cols
        return ToolResult(data, _images([p], 1), f"photo {p.id}")
    if name == "list_collections":
        rows = ctx.db.fetch_all(
            """SELECT c.id, c.name, c.kind, c.place, c.start_at, c.end_at, count(cp.photo_id) AS n
               FROM collections c LEFT JOIN collection_photos cp ON cp.collection_id = c.id
               GROUP BY c.id ORDER BY c.start_at DESC NULLS LAST"""
        )
        return ToolResult({"collections": [{"id": r["id"], "name": r["name"], "kind": r["kind"], "place": r["place"], "photos": r["n"],
                                            "start": r["start_at"].date().isoformat() if r["start_at"] else None,
                                            "end": r["end_at"].date().isoformat() if r["end_at"] else None} for r in rows]},
                          [], f"{len(rows)} collections")
    if name == "list_photos":
        k = max(1, min(int(args.get("k", 12)), 60))
        rows, total = dbmod.list_photos(ctx.db, _flt(args), sort=str(args.get("sort", "newest")), page=1, page_size=k)
        photos = [serializers.photo(r) for r in rows]
        return ToolResult({"results": [_brief(p) for p in photos], "shown": len(photos), "total": total},
                          _images(photos, config.CHAT_IMAGE_LIMIT), f"{len(photos)} of {total} photos")
    raise ValueError(f"unknown tool {name}")
