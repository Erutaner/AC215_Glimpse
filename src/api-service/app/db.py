"""Postgres access: a small connection pool plus the query helpers used by the
routers. Everything returns plain dicts."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from . import config

log = logging.getLogger("glimpse.api.db")

PHOTO_COLUMNS = """
    p.id, p.filename, p.rel_path, p.width, p.height, p.format, p.bytes, p.taken_at, p.taken_at_source,
    p.year, p.month, p.weekday, p.hour, p.city, p.region, p.country, p.place,
    p.camera_make, p.camera_model, p.lens, p.iso, p.f_number, p.exposure_time, p.focal_length, p.artist, p.copyright,
    p.is_screenshot, p.sharpness, p.brightness, p.clipped_frac, p.aesthetic, p.quality, p.tags, p.tag_scores,
    p.embedded_model, p.dup_group_id, p.event_id, p.deleted_at, p.ingested_at,
    (f.photo_id IS NOT NULL) AS favorite
"""
PHOTO_FROM = "FROM photos p LEFT JOIN favorites f ON f.photo_id = p.id"


class Database:
    def __init__(self, conninfo: str = config.DATABASE_URL):
        self.pool = ConnectionPool(conninfo, min_size=1, max_size=8, kwargs={"row_factory": dict_row}, open=False)

    def open(self, retries: int = 30, delay: float = 2.0) -> None:
        last: Exception | None = None
        for _ in range(retries):
            try:
                self.pool.open()
                with self.pool.connection() as conn:
                    conn.execute("SELECT 1")
                log.info("connected to Postgres")
                return
            except Exception as e:
                last = e
                time.sleep(delay)
        raise RuntimeError(f"could not connect to Postgres: {last}")

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def conn(self) -> Iterator[Any]:
        with self.pool.connection() as conn:
            yield conn

    def fetch_all(self, sql: str, params: Any = None) -> list[dict]:
        with self.conn() as conn:
            return conn.execute(sql, params).fetchall()

    def fetch_one(self, sql: str, params: Any = None) -> dict | None:
        with self.conn() as conn:
            return conn.execute(sql, params).fetchone()

    def execute(self, sql: str, params: Any = None) -> int:
        with self.conn() as conn:
            cur = conn.execute(sql, params)
            return cur.rowcount


# ---- filters ------------------------------------------------------------------

@dataclass
class PhotoFilter:
    year: int | None = None
    month: int | None = None
    country: str | None = None
    city: str | None = None
    place: str | None = None
    camera: str | None = None
    date_from: str | None = None       # ISO date/datetime
    date_to: str | None = None
    collection_id: str | None = None
    event_id: str | None = None
    dup_group_id: str | None = None
    favorites_only: bool = False
    include_screenshots: bool = False
    screenshots_only: bool = False
    include_deleted: bool = False
    deleted_only: bool = False
    ids: list[str] | None = None
    tag: str | None = None

    def where(self) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if self.deleted_only:
            clauses.append("p.deleted_at IS NOT NULL")
        elif not self.include_deleted:
            clauses.append("p.deleted_at IS NULL")
        if self.screenshots_only:
            clauses.append("p.is_screenshot")
        elif not self.include_screenshots:
            clauses.append("NOT p.is_screenshot")
        if self.year is not None:
            clauses.append("p.year = %s"); params.append(self.year)
        if self.month is not None:
            clauses.append("p.month = %s"); params.append(self.month)
        if self.country:
            clauses.append("p.country ILIKE %s"); params.append(self.country)
        if self.city:
            clauses.append("p.city ILIKE %s"); params.append(self.city)
        if self.place:
            clauses.append("(p.place ILIKE %s OR p.city ILIKE %s OR p.country ILIKE %s OR p.region ILIKE %s)")
            params.extend([f"%{self.place}%", f"%{self.place}%", f"%{self.place}%", f"%{self.place}%"])
        if self.camera:
            clauses.append("(p.camera_model ILIKE %s OR p.camera_make ILIKE %s)")
            params.extend([f"%{self.camera}%", f"%{self.camera}%"])
        if self.date_from:
            clauses.append("p.taken_at >= %s"); params.append(self.date_from)
        if self.date_to:
            clauses.append("p.taken_at < %s"); params.append(self.date_to)
        if self.collection_id:
            clauses.append("p.id IN (SELECT photo_id FROM collection_photos WHERE collection_id = %s)"); params.append(self.collection_id)
        if self.event_id:
            clauses.append("p.event_id = %s"); params.append(self.event_id)
        if self.dup_group_id:
            clauses.append("p.dup_group_id = %s"); params.append(self.dup_group_id)
        if self.favorites_only:
            clauses.append("f.photo_id IS NOT NULL")
        if self.ids is not None:
            clauses.append("p.id = ANY(%s)"); params.append(list(self.ids))
        if self.tag:
            clauses.append("%s = ANY(p.tags)"); params.append(self.tag)
        return (" AND ".join(clauses) if clauses else "TRUE"), params

    def chroma_where(self) -> dict | None:
        """The subset of filters Chroma can apply before ranking."""
        conds: list[dict] = []
        if not self.include_deleted:
            conds.append({"deleted": {"$eq": False}})
        if self.screenshots_only:
            conds.append({"is_screenshot": {"$eq": True}})
        elif not self.include_screenshots:
            conds.append({"is_screenshot": {"$eq": False}})
        if self.year is not None:
            conds.append({"year": {"$eq": int(self.year)}})
        if self.month is not None:
            conds.append({"month": {"$eq": int(self.month)}})
        if self.country:
            conds.append({"country": {"$eq": self.country}})
        if self.city:
            conds.append({"city": {"$eq": self.city}})
        if self.event_id:
            conds.append({"event_id": {"$eq": self.event_id}})
        if self.date_from:
            conds.append({"ts": {"$gte": _epoch(self.date_from)}})
        if self.date_to:
            conds.append({"ts": {"$lt": _epoch(self.date_to)}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def needs_sql_postfilter(self) -> bool:
        return bool(self.place or self.camera or self.collection_id or self.dup_group_id or self.favorites_only or self.ids or self.tag)


def _epoch(iso: str) -> int:
    from datetime import datetime, timezone

    text = iso.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text[:25] if "T" in text else text[:10], fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            continue
    raise ValueError(f"bad date: {iso}")


SORTS = {
    "newest": "p.taken_at DESC NULLS LAST, p.id",
    "oldest": "p.taken_at ASC NULLS LAST, p.id",
    "quality": "p.quality DESC NULLS LAST, p.id",
    "random": "md5(p.id || %s)",
}


def list_photos(db: Database, flt: PhotoFilter, sort: str = "newest", page: int = 1, page_size: int = 60, seed: str = "x") -> tuple[list[dict], int]:
    where, params = flt.where()
    order = SORTS.get(sort, SORTS["newest"])
    order_params = [seed] if sort == "random" else []
    total = db.fetch_one(f"SELECT count(*) AS n {PHOTO_FROM} WHERE {where}", params)["n"]
    rows = db.fetch_all(
        f"SELECT {PHOTO_COLUMNS} {PHOTO_FROM} WHERE {where} ORDER BY {order} LIMIT %s OFFSET %s",
        [*params, *order_params, page_size, (page - 1) * page_size],
    )
    return rows, total


def photos_by_ids(db: Database, ids: list[str], include_deleted: bool = True) -> dict[str, dict]:
    if not ids:
        return {}
    extra = "" if include_deleted else " AND p.deleted_at IS NULL"
    rows = db.fetch_all(f"SELECT {PHOTO_COLUMNS} {PHOTO_FROM} WHERE p.id = ANY(%s){extra}", (list(ids),))
    return {r["id"]: r for r in rows}


def get_photo(db: Database, photo_id: str) -> dict | None:
    return db.fetch_one(f"SELECT {PHOTO_COLUMNS} {PHOTO_FROM} WHERE p.id = %s", (photo_id,))
