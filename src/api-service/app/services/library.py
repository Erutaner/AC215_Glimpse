"""Library-level operations: summary, uploads, duplicates, collections, favorites."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .. import config, db as dbmod, schemas, serializers
from . import stats as statsmod
from .context import AppContext

log = logging.getLogger("glimpse.api.library")


# ---- summary ---------------------------------------------------------------------

def summary(ctx: AppContext) -> schemas.LibrarySummary:
    db = ctx.db
    base = dbmod.PhotoFilter()
    counts = db.fetch_one(
        """SELECT count(*) FILTER (WHERE deleted_at IS NULL AND NOT is_screenshot) AS photos,
                  count(*) FILTER (WHERE deleted_at IS NULL AND is_screenshot) AS screenshots,
                  count(*) FILTER (WHERE deleted_at IS NOT NULL) AS deleted,
                  count(*) AS rows,
                  min(taken_at) FILTER (WHERE deleted_at IS NULL) AS first,
                  max(taken_at) FILTER (WHERE deleted_at IS NULL) AS last
           FROM photos"""
    )
    aliases = db.fetch_one("SELECT count(*) n FROM photo_aliases")["n"]
    favs = db.fetch_one("SELECT count(*) n FROM favorites")["n"]
    cols = db.fetch_one("SELECT count(*) n, count(*) FILTER (WHERE kind='auto') auto FROM collections")
    dups = db.fetch_one("SELECT count(*) n, count(*) FILTER (WHERE resolved_at IS NULL) open FROM dup_groups")
    last_run = db.fetch_one("SELECT * FROM ingest_runs ORDER BY id DESC LIMIT 1")
    return schemas.LibrarySummary(
        total_photos=counts["photos"], total_files=counts["rows"] + aliases, screenshots=counts["screenshots"],
        deleted=counts["deleted"], favorites=favs, first_photo=counts["first"], last_photo=counts["last"],
        years=statsmod.stats(ctx, "year", base).rows,
        countries=statsmod.stats(ctx, "country", base, limit=12).rows,
        cameras=statsmod.stats(ctx, "camera", base, limit=8).rows,
        collections=cols["n"], auto_collections=cols["auto"],
        dup_groups=dups["n"], dup_groups_unresolved=dups["open"],
        pending_ingest=pending_count(ctx),
        embed_model=ctx.embed.model_name,
        llm=ctx.llm.name,
        last_ingest={k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in last_run.items()} if last_run else None,
    )


# ---- uploads ---------------------------------------------------------------------

SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def save_upload(filename: str, data: bytes) -> str:
    """Store a new file in the library inbox; the processor picks it up."""
    ext = Path(filename).suffix.lower() or ".jpg"
    stem = SAFE_NAME.sub("_", Path(filename).stem)[:60] or "photo"
    now = datetime.now(timezone.utc)
    folder = config.UPLOAD_DIR / now.strftime("%Y-%m")
    folder.mkdir(parents=True, exist_ok=True)
    rel = f"uploads/{now.strftime('%Y-%m')}/{now.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}_{stem}{ext}"
    (config.LIBRARY_DIR / rel).write_bytes(data)
    return rel


def pending_files(ctx: AppContext) -> list[str]:
    """Files in the library that the processor has not ingested yet."""
    known = {r["rel_path"] for r in ctx.db.fetch_all("SELECT rel_path FROM photos UNION ALL SELECT rel_path FROM photo_aliases")}
    out: list[str] = []
    root = config.LIBRARY_DIR
    if not root.exists():
        return out
    for p in root.rglob("*"):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}:
            rel = p.relative_to(root).as_posix()
            if rel not in known:
                out.append(rel)
    return sorted(out)


def pending_count(ctx: AppContext) -> int:
    return len(pending_files(ctx))


# ---- duplicates ------------------------------------------------------------------

def duplicate_groups(ctx: AppContext, only_unresolved: bool = False, limit: int = 200) -> list[schemas.DupGroup]:
    where = "WHERE g.resolved_at IS NULL" if only_unresolved else ""
    groups = ctx.db.fetch_all(f"SELECT g.* FROM dup_groups g {where} ORDER BY g.size DESC, g.id LIMIT %s", (limit,))
    if not groups:
        return []
    rows = ctx.db.fetch_all(
        f"SELECT {dbmod.PHOTO_COLUMNS} {dbmod.PHOTO_FROM} WHERE p.dup_group_id = ANY(%s) OR p.id = ANY(%s) ORDER BY p.taken_at",
        ([g["id"] for g in groups], [g["best_photo_id"] for g in groups]),
    )
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["dup_group_id"], []).append(r)
    out = []
    for g in groups:
        members = by_group.get(g["id"], [])
        out.append(schemas.DupGroup(id=g["id"], best_photo_id=g["best_photo_id"], size=g["size"], method=g["method"],
                                    resolved=g["resolved_at"] is not None, photos=[serializers.photo(r) for r in members]))
    return out


def resolve_group(ctx: AppContext, group_id: str, req: schemas.ResolveRequest) -> schemas.DupGroup:
    group = ctx.db.fetch_one("SELECT * FROM dup_groups WHERE id = %s", (group_id,))
    if not group:
        raise KeyError(group_id)
    members = {r["id"] for r in ctx.db.fetch_all("SELECT id FROM photos WHERE dup_group_id = %s", (group_id,))}
    to_delete = [pid for pid in req.delete if pid in members and pid not in req.keep]
    if to_delete and len(to_delete) >= len(members):
        raise ValueError("keep at least one photo of the group")
    with ctx.db.conn() as conn:
        if to_delete:
            conn.execute("UPDATE photos SET deleted_at = now() WHERE id = ANY(%s)", (to_delete,))
        if req.keep:
            conn.execute("UPDATE photos SET deleted_at = NULL WHERE id = ANY(%s) AND dup_group_id = %s", (req.keep, group_id))
        conn.execute("UPDATE dup_groups SET resolved_at = now() WHERE id = %s", (group_id,))
    ctx.store.set_deleted(to_delete, True)
    if req.keep:
        ctx.store.set_deleted([pid for pid in req.keep if pid in members], False)
    return next(g for g in duplicate_groups(ctx) if g.id == group_id)


def restore_photo(ctx: AppContext, photo_id: str) -> None:
    ctx.db.execute("UPDATE photos SET deleted_at = NULL WHERE id = %s", (photo_id,))
    ctx.store.set_deleted([photo_id], False)


def delete_photo(ctx: AppContext, photo_id: str) -> None:
    ctx.db.execute("UPDATE photos SET deleted_at = now() WHERE id = %s", (photo_id,))
    ctx.store.set_deleted([photo_id], True)


# ---- collections -----------------------------------------------------------------

def _collection_row(ctx: AppContext, r: dict) -> schemas.Collection:
    cover = dbmod.get_photo(ctx.db, r["cover_photo_id"]) if r.get("cover_photo_id") else None
    if cover is None and r.get("first_photo_id"):
        cover = dbmod.get_photo(ctx.db, r["first_photo_id"])
    return schemas.Collection(
        id=r["id"], name=r["name"], kind=r["kind"], description=r.get("description"),
        cover=serializers.photo(cover) if cover else None, photo_count=r.get("n", 0),
        start_at=r.get("start_at"), end_at=r.get("end_at"), place=r.get("place"),
    )


COLLECTION_SQL = """
    SELECT c.*, count(cp.photo_id) FILTER (WHERE p.deleted_at IS NULL) AS n,
           (SELECT photo_id FROM collection_photos cp2 JOIN photos p2 ON p2.id = cp2.photo_id
             WHERE cp2.collection_id = c.id AND p2.deleted_at IS NULL ORDER BY p2.quality DESC NULLS LAST LIMIT 1) AS first_photo_id
    FROM collections c
    LEFT JOIN collection_photos cp ON cp.collection_id = c.id
    LEFT JOIN photos p ON p.id = cp.photo_id
"""


def list_collections(ctx: AppContext, kind: str | None = None) -> list[schemas.Collection]:
    where = "WHERE c.kind = %s" if kind else ""
    rows = ctx.db.fetch_all(f"{COLLECTION_SQL} {where} GROUP BY c.id ORDER BY c.kind, c.start_at DESC NULLS LAST, c.created_at DESC", (kind,) if kind else None)
    return [_collection_row(ctx, r) for r in rows]


def get_collection(ctx: AppContext, cid: str) -> schemas.Collection | None:
    row = ctx.db.fetch_one(f"{COLLECTION_SQL} WHERE c.id = %s GROUP BY c.id", (cid,))
    return _collection_row(ctx, row) if row else None


def create_collection(ctx: AppContext, req: schemas.CollectionCreate) -> schemas.Collection:
    cid = "col-" + uuid.uuid4().hex[:10]
    with ctx.db.conn() as conn:
        conn.execute("INSERT INTO collections (id, name, kind, description) VALUES (%s, %s, 'manual', %s)", (cid, req.name.strip(), req.description))
        for pid in req.photo_ids:
            conn.execute("INSERT INTO collection_photos (collection_id, photo_id) VALUES (%s, %s) ON CONFLICT DO NOTHING", (cid, pid))
    return get_collection(ctx, cid)


def update_collection(ctx: AppContext, cid: str, req: schemas.CollectionUpdate) -> schemas.Collection | None:
    sets, params = [], []
    if req.name is not None:
        sets.append("name = %s"); params.append(req.name.strip())
    if req.description is not None:
        sets.append("description = %s"); params.append(req.description)
    if req.cover_photo_id is not None:
        sets.append("cover_photo_id = %s"); params.append(req.cover_photo_id)
    if sets:
        ctx.db.execute(f"UPDATE collections SET {', '.join(sets)}, updated_at = now() WHERE id = %s", [*params, cid])
    return get_collection(ctx, cid)


def delete_collection(ctx: AppContext, cid: str) -> bool:
    return ctx.db.execute("DELETE FROM collections WHERE id = %s AND kind = 'manual'", (cid,)) > 0


def add_to_collection(ctx: AppContext, cid: str, photo_ids: list[str]) -> schemas.Collection | None:
    with ctx.db.conn() as conn:
        for pid in photo_ids:
            conn.execute("INSERT INTO collection_photos (collection_id, photo_id) VALUES (%s, %s) ON CONFLICT DO NOTHING", (cid, pid))
        conn.execute("UPDATE collections SET updated_at = now() WHERE id = %s", (cid,))
    return get_collection(ctx, cid)


def remove_from_collection(ctx: AppContext, cid: str, photo_id: str) -> schemas.Collection | None:
    ctx.db.execute("DELETE FROM collection_photos WHERE collection_id = %s AND photo_id = %s", (cid, photo_id))
    return get_collection(ctx, cid)


def collections_of_photo(ctx: AppContext, photo_id: str) -> list[dict]:
    return ctx.db.fetch_all(
        "SELECT c.id, c.name, c.kind FROM collections c JOIN collection_photos cp ON cp.collection_id = c.id WHERE cp.photo_id = %s ORDER BY c.kind, c.name",
        (photo_id,),
    )


# ---- favorites -------------------------------------------------------------------

def set_favorite(ctx: AppContext, photo_id: str, on: bool) -> None:
    if on:
        ctx.db.execute("INSERT INTO favorites (photo_id) VALUES (%s) ON CONFLICT DO NOTHING", (photo_id,))
    else:
        ctx.db.execute("DELETE FROM favorites WHERE photo_id = %s", (photo_id,))
