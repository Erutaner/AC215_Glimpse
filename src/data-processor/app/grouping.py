"""Library-wide second pass: near-duplicate groups and events (auto
collections). Runs over all photos after every ingest batch."""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from . import config

log = logging.getLogger("glimpse.processor.grouping")


# ---- helpers ---------------------------------------------------------------------

def _hex_to_bits(h: str | None) -> int | None:
    try:
        return int(h, 16) if h else None
    except ValueError:
        return None


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ---- duplicates -------------------------------------------------------------------

@dataclass
class DupGroup:
    id: str
    members: list[str]
    best: str
    methods: set[str] = field(default_factory=set)


def find_duplicate_groups(photos: list[dict[str, Any]], vec_ids: list[str], vectors: np.ndarray) -> list[DupGroup]:
    """photos: rows with id, taken_at, phash, quality, is_screenshot."""
    rows = [p for p in photos if not p["is_screenshot"]]
    if len(rows) < 2:
        return []
    index = {pid: i for i, pid in enumerate(vec_ids)}
    n = len(rows)
    ids = [p["id"] for p in rows]
    have_vec = [p["id"] in index for p in rows]
    V = np.zeros((n, vectors.shape[1] if vectors.ndim == 2 else 1), dtype=np.float32)
    for i, p in enumerate(rows):
        if have_vec[i]:
            V[i] = vectors[index[p["id"]]]
    sims = V @ V.T
    ph = [_hex_to_bits(p["phash"]) for p in rows]
    ts = [p["taken_at"].timestamp() if p["taken_at"] else None for p in rows]

    uf = UnionFind(n)
    methods: dict[tuple[int, int], set[str]] = {}
    # candidate pairs: cosine above the loose threshold (vectorised), then verify
    cand = np.argwhere(np.triu(sims >= config.DUP_COS_LOOSE, k=1))
    for i, j in cand:
        i, j = int(i), int(j)
        cos = float(sims[i, j])
        hd = hamming(ph[i], ph[j]) if ph[i] is not None and ph[j] is not None else 64
        dt = abs(ts[i] - ts[j]) if ts[i] is not None and ts[j] is not None else None
        why: set[str] = set()
        if hd <= config.DUP_PHASH_STRICT:
            why.add("phash")
        if cos >= config.DUP_COS_STRICT:
            why.add("clip")
        if dt is not None and dt <= config.DUP_TIME_WINDOW_S and (cos >= config.DUP_COS_LOOSE or hd <= config.DUP_PHASH_LOOSE):
            why.add("burst")
        if why:
            uf.union(i, j)
            methods[(i, j)] = why
    # pHash-only pairs with no usable vector similarity (e.g. missing embedding)
    for i in range(n):
        if ph[i] is None or have_vec[i]:
            continue
        for j in range(i + 1, n):
            if ph[j] is not None and hamming(ph[i], ph[j]) <= config.DUP_PHASH_STRICT:
                uf.union(i, j)
                methods[(i, j)] = {"phash"}

    buckets: dict[int, list[int]] = {}
    for i in range(n):
        buckets.setdefault(uf.find(i), []).append(i)
    groups: list[DupGroup] = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        member_ids = sorted(ids[i] for i in members)
        gid = "dg-" + hashlib.sha1("|".join(member_ids).encode()).hexdigest()[:12]
        best = max(members, key=lambda i: (rows[i]["quality"] or 0.0, -(ts[i] or 0)))
        why: set[str] = set()
        for (a, b), w in methods.items():
            if a in members and b in members:
                why |= w
        groups.append(DupGroup(gid, member_ids, ids[best], why))
    log.info("duplicate groups: %d (covering %d photos)", len(groups), sum(len(g.members) for g in groups))
    return groups


# ---- events / auto collections ---------------------------------------------------

@dataclass
class Event:
    id: str
    photo_ids: list[str]
    start: datetime
    end: datetime
    place: str | None
    city: str | None
    country: str | None
    cover: str

    @property
    def name(self) -> str:
        where = self.city or self.country or "Somewhere"
        if self.start.date() == self.end.date():
            when = f"{self.start.strftime('%b')} {self.start.day}, {self.start.year}"
        elif self.start.month == self.end.month and self.start.year == self.end.year:
            when = self.start.strftime("%b %Y")
        else:
            when = f"{self.start.strftime('%b')}–{self.end.strftime('%b %Y')}"
        return f"{where} · {when}"


def _same_place(a: dict, b: dict) -> bool:
    if a.get("lat") is None or b.get("lat") is None:
        return (a.get("city") or a.get("country")) == (b.get("city") or b.get("country"))
    return haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) <= config.EVENT_MOVE_KM


def find_events(photos: list[dict[str, Any]]) -> list[Event]:
    """Split the timeline into events using time gaps and movement."""
    rows = [p for p in photos if p["taken_at"] is not None and not p["is_screenshot"]]
    rows.sort(key=lambda p: p["taken_at"])
    events: list[list[dict]] = []
    for p in rows:
        if not events:
            events.append([p])
            continue
        prev = events[-1][-1]
        gap_h = (p["taken_at"] - prev["taken_at"]).total_seconds() / 3600.0
        moved = not _same_place(prev, p)
        if gap_h > config.EVENT_GAP_HOURS or (moved and gap_h > config.EVENT_GAP_HOURS_IF_MOVED):
            events.append([p])
        else:
            events[-1].append(p)

    # merge tiny events into a neighbour at the same place within 3 days
    merged: list[list[dict]] = []
    for ev in events:
        if merged and len(ev) < 3:
            prev = merged[-1]
            gap_d = (ev[0]["taken_at"] - prev[-1]["taken_at"]).total_seconds() / 86400.0
            if gap_d <= 3 and _same_place(prev[-1], ev[0]):
                prev.extend(ev)
                continue
        merged.append(ev)

    out: list[Event] = []
    for ev in merged:
        places = [p["place"] for p in ev if p.get("place")]
        cities = [p["city"] for p in ev if p.get("city")]
        countries = [p["country"] for p in ev if p.get("country")]
        place = max(set(places), key=places.count) if places else None
        city = max(set(cities), key=cities.count) if cities else None
        country = max(set(countries), key=countries.count) if countries else None
        cover = max(ev, key=lambda p: p["quality"] or 0.0)["id"]
        eid = "ev-" + hashlib.sha1(ev[0]["id"].encode()).hexdigest()[:12]
        out.append(Event(eid, [p["id"] for p in ev], ev[0]["taken_at"], ev[-1]["taken_at"], place, city, country, cover))
    log.info("events: %d (%d qualify as collections)", len(out),
             sum(1 for e in out if len(e.photo_ids) >= config.EVENT_MIN_PHOTOS_FOR_COLLECTION))
    return out
