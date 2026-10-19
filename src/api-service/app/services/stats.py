"""Counting and grouping over the metadata database."""

from __future__ import annotations

import calendar

from .. import db as dbmod, schemas
from .context import AppContext

GROUPS = {
    "year": ("p.year", "p.year"),
    "month": ("to_char(p.taken_at, 'YYYY-MM')", "to_char(p.taken_at, 'YYYY-MM')"),
    "month_of_year": ("p.month", "p.month"),
    "country": ("p.country", "p.country"),
    "city": ("p.place", "p.place"),
    "camera": ("coalesce(p.camera_model, p.camera_make)", "coalesce(p.camera_model, p.camera_make)"),
    "weekday": ("p.weekday", "p.weekday"),
    "hour": ("p.hour", "p.hour"),
    "tag": ("t.tag", "t.tag"),
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _label(by: str, key) -> str:
    if key is None:
        return "Unknown"
    if by == "weekday":
        return WEEKDAYS[int(key)] if 0 <= int(key) < 7 else str(key)
    if by == "hour":
        h = int(key)
        return f"{h % 12 or 12} {'am' if h < 12 else 'pm'}"
    if by == "month_of_year":
        return calendar.month_abbr[int(key)]
    return str(key)


def stats(ctx: AppContext, by: str, flt: dbmod.PhotoFilter, limit: int = 50) -> schemas.StatsResponse:
    if by not in GROUPS:
        raise ValueError(f"unknown grouping {by!r}; choose from {', '.join(GROUPS)}")
    expr, _ = GROUPS[by]
    where, params = flt.where()
    source = dbmod.PHOTO_FROM
    if by == "tag":
        source += ", LATERAL unnest(p.tags) AS t(tag)"
    order = "count DESC" if by in ("country", "city", "camera", "tag") else f"{expr} ASC"
    rows = ctx.db.fetch_all(
        f"SELECT {expr} AS key, count(*) AS count {source} WHERE {where} GROUP BY {expr} ORDER BY {order} LIMIT %s",
        [*params, limit],
    )
    total = ctx.db.fetch_one(f"SELECT count(*) AS n {dbmod.PHOTO_FROM} WHERE {where}", params)["n"]
    return schemas.StatsResponse(
        by=by,
        rows=[schemas.StatRow(key=str(r["key"]) if r["key"] is not None else "", label=_label(by, r["key"]), count=r["count"]) for r in rows],
        total=total,
    )


def count(ctx: AppContext, flt: dbmod.PhotoFilter) -> int:
    where, params = flt.where()
    return ctx.db.fetch_one(f"SELECT count(*) AS n {dbmod.PHOTO_FROM} WHERE {where}", params)["n"]
