"""Per-file ingestion and the library-wide second pass."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

from . import concepts, config, db, geocode, quality
from .embed_client import EmbedClient
from .exif import read_exif
from .grouping import find_duplicate_groups, find_events
from .vectorstore import VectorStore

log = logging.getLogger("glimpse.processor.pipeline")


def discover(root: Path) -> list[str]:
    """Image files under the library root, as POSIX paths relative to it."""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if name.startswith(".") or Path(name).suffix.lower() not in config.IMAGE_EXTENSIONS:
                continue
            out.append(Path(dirpath, name).relative_to(root).as_posix())
    out.sort()
    return out


def data_version() -> str | None:
    """md5 recorded by DVC for the raw library, if the .dvc file is present."""
    try:
        for line in config.DVC_FILE.read_text().splitlines():
            line = line.strip()
            if line.startswith("- md5:") or line.startswith("md5:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


@dataclass
class Prepared:
    rel_path: str
    row: dict[str, Any]
    signals: quality.QualitySignals


def _derived(img: Image.Image, photo_id: str) -> None:
    """Thumbnail + display copies. Derived files carry no EXIF (and so no GPS)."""
    for folder, side, q in ((config.THUMB_DIR, config.THUMB_SIDE, 82), (config.DISPLAY_DIR, config.DISPLAY_SIDE, 90)):
        folder.mkdir(parents=True, exist_ok=True)
        copy = img.copy()
        copy.thumbnail((side, side), Image.LANCZOS)
        copy.convert("RGB").save(folder / f"{photo_id}.jpg", format="JPEG", quality=q, optimize=True)


def prepare(rel_path: str, conn) -> Prepared | str | None:
    """Everything that does not need the model. Returns Prepared, or the id of an
    existing photo when the bytes are an exact duplicate, or None on failure."""
    path = config.LIBRARY_DIR / rel_path
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    existing = db.photo_id_for_sha(conn, sha)
    if existing:
        return existing

    with Image.open(path) as im:
        im.load()
        fmt = im.format
        ex = read_exif(im)
        img = ImageOps.exif_transpose(im).convert("RGB")
    width, height = img.size
    photo_id = sha[:12]

    taken_at, source = ex.taken_at, "exif"
    if taken_at is None:
        taken_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        source = "file_mtime"
    elif taken_at.tzinfo is None:
        taken_at = taken_at.replace(tzinfo=timezone.utc)   # naive EXIF time: assume UTC

    place = geocode.reverse(ex.lat, ex.lon) if ex.lat is not None and ex.lon is not None else None
    sig = quality.measure(img)
    ph, dh = str(imagehash.phash(img)), str(imagehash.dhash(img))
    _derived(img, photo_id)

    row: dict[str, Any] = {
        "id": photo_id,
        "rel_path": rel_path,
        "filename": path.name,
        "sha256": sha,
        "bytes": len(data),
        "width": width,
        "height": height,
        "format": fmt,
        "taken_at": taken_at,
        "taken_at_source": source,
        "year": taken_at.year,
        "month": taken_at.month,
        "weekday": taken_at.weekday(),
        "hour": taken_at.hour,
        "lat": ex.lat,
        "lon": ex.lon,
        "city": place.city if place else None,
        "region": place.region if place else None,
        "country": place.country if place else None,
        "place": place.label if place else None,
        "camera_make": ex.make,
        "camera_model": ex.model,
        "lens": ex.lens,
        "iso": ex.iso,
        "f_number": ex.f_number,
        "exposure_time": ex.exposure_time,
        "focal_length": ex.focal_length,
        "artist": ex.artist,
        "copyright": ex.copyright,
        "sharpness": round(sig.sharpness, 2),
        "brightness": round(sig.brightness, 4),
        "clipped_frac": round(sig.clipped_frac, 4),
        "phash": ph,
        "dhash": dh,
        "is_screenshot": quality.looks_like_screenshot(sig, width, height, ex.has_camera),
    }
    return Prepared(rel_path, row, sig)


class Processor:
    def __init__(self, conn, embed: EmbedClient, store: VectorStore):
        self.conn = conn
        self.embed = embed
        self.store = store
        self.model_name = embed.model_name()
        self.concept_vecs = embed.embed_texts(concepts.prompts())
        log.info("embedded %d concept prompts with %s", len(concepts.VOCABULARY), self.model_name)

    # ---- batch ingest ------------------------------------------------------

    def ingest(self, rel_paths: list[str], mode: str) -> dict[str, int]:
        run_id = db.start_run(self.conn, mode, self.model_name, data_version())
        counts = {"n_scanned": len(rel_paths), "n_new": 0, "n_aliases": 0, "n_failed": 0}
        t0 = time.time()
        for start in range(0, len(rel_paths), config.EMBED_BATCH):
            chunk = rel_paths[start : start + config.EMBED_BATCH]
            prepared: list[Prepared] = []
            seen_in_batch: dict[str, str] = {}          # sha256 -> photo id, for copies inside one batch
            deferred_aliases: list[tuple[str, str, str]] = []
            with db.tx(self.conn) as cur:
                for rel in chunk:
                    try:
                        res = prepare(rel, self.conn)
                    except Exception as e:
                        log.warning("skip %s: %s: %s", rel, type(e).__name__, e)
                        counts["n_failed"] += 1
                        continue
                    if res is None:
                        counts["n_failed"] += 1
                    elif isinstance(res, str):
                        sha = hashlib.sha256((config.LIBRARY_DIR / rel).read_bytes()).hexdigest()
                        db.insert_alias(cur, rel, res, sha)
                        counts["n_aliases"] += 1
                    elif res.row["sha256"] in seen_in_batch:
                        deferred_aliases.append((rel, seen_in_batch[res.row["sha256"]], res.row["sha256"]))
                    else:
                        seen_in_batch[res.row["sha256"]] = res.row["id"]
                        prepared.append(res)
            if prepared:
                self._embed_and_store(prepared, counts)
            if deferred_aliases:
                with db.tx(self.conn) as cur:
                    for rel, pid, sha in deferred_aliases:
                        db.insert_alias(cur, rel, pid, sha)
                        counts["n_aliases"] += 1
            done = min(start + config.EMBED_BATCH, len(rel_paths))
            log.info("ingested %d/%d (new %d, aliases %d, failed %d) %.0fs", done, len(rel_paths),
                     counts["n_new"], counts["n_aliases"], counts["n_failed"], time.time() - t0)
        db.finish_run(self.conn, run_id, **counts)
        return counts

    def _embed_and_store(self, prepared: list[Prepared], counts: dict[str, int]) -> None:
        rels = [f"raw/library/{p.rel_path}" for p in prepared]
        items, errors = self.embed.embed_paths(rels)
        for err in errors:
            log.warning("embedding failed for %s: %s", err.get("path"), err.get("error"))
        by_path = {it.path: it for it in items}
        ok = [p for p in prepared if f"raw/library/{p.rel_path}" in by_path]
        counts["n_failed"] += len(prepared) - len(ok)
        if not ok:
            return
        vecs = np.stack([by_path[f"raw/library/{p.rel_path}"].vector for p in ok])
        tagged = concepts.tag(vecs, self.concept_vecs)
        ids, metas, rows = [], [], []
        for p, (tags, scores, shot_prob) in zip(ok, tagged):
            emb = by_path[f"raw/library/{p.rel_path}"]
            row = p.row
            row["aesthetic"] = round(emb.aesthetic, 3) if emb.aesthetic is not None else None
            row["quality"] = quality.combined_quality(p.signals, emb.aesthetic)
            row["tags"] = tags
            row["tag_scores"] = scores
            row["embedded_model"] = self.model_name
            if not row["is_screenshot"]:
                row["is_screenshot"] = quality.looks_like_screenshot(
                    p.signals, row["width"], row["height"], bool(row["camera_make"] or row["camera_model"]), shot_prob
                )
            ids.append(row["id"])
            metas.append(self._metadata(row))
            rows.append(row)
        # vectors first: an orphan vector is harmless, a photo row without a vector is invisible to search
        self.store.upsert(ids, vecs, metas)
        with db.tx(self.conn) as cur:
            for row in rows:
                db.insert_photo(cur, row)
                counts["n_new"] += 1

    def repair_missing_vectors(self) -> int:
        """Re-embed photos that exist in Postgres but not in Chroma (e.g. after a crash mid-batch)."""
        rows = self.conn.execute("SELECT id, rel_path, year, month, taken_at, country, city, place, camera_model, is_screenshot, dup_group_id, event_id FROM photos WHERE deleted_at IS NULL").fetchall()
        self.conn.commit()
        have = set(self.store.all_vectors()[0]) if rows else set()
        missing = [r for r in rows if r["id"] not in have]
        if not missing:
            return 0
        log.warning("%d photos have no vector; re-embedding", len(missing))
        for start in range(0, len(missing), config.EMBED_BATCH):
            chunk = missing[start : start + config.EMBED_BATCH]
            items, errors = self.embed.embed_paths([f"raw/library/{r['rel_path']}" for r in chunk])
            by_path = {it.path: it for it in items}
            ids, vecs, metas = [], [], []
            for r in chunk:
                it = by_path.get(f"raw/library/{r['rel_path']}")
                if it is None:
                    continue
                ids.append(r["id"])
                vecs.append(it.vector)
                metas.append(self._metadata(dict(r)))
            if ids:
                self.store.upsert(ids, np.stack(vecs), metas)
        return len(missing)

    @staticmethod
    def _metadata(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "year": row["year"],
            "month": row["month"],
            "ts": int(row["taken_at"].timestamp()),
            "country": row.get("country"),
            "city": row.get("city"),
            "place": row.get("place"),
            "camera_model": row.get("camera_model"),
            "is_screenshot": bool(row["is_screenshot"]),
            "deleted": False,
            "dup_group": row.get("dup_group_id"),
            "event_id": row.get("event_id"),
        }

    # ---- second pass -------------------------------------------------------

    def regroup(self) -> None:
        photos = db.all_photos_for_grouping(self.conn)
        vec_ids, vectors = self.store.all_vectors()
        groups = find_duplicate_groups(photos, vec_ids, vectors)
        events = find_events(photos)

        with db.tx(self.conn) as cur:
            cur.execute("SELECT id, resolved_at FROM dup_groups")
            resolved = {r["id"]: r["resolved_at"] for r in cur.fetchall()}
            cur.execute("UPDATE photos SET dup_group_id = NULL, event_id = NULL WHERE deleted_at IS NULL")
            cur.execute("DELETE FROM dup_groups")
            for g in groups:
                cur.execute(
                    "INSERT INTO dup_groups (id, best_photo_id, size, method, resolved_at) VALUES (%s, %s, %s, %s, %s)",
                    (g.id, g.best, len(g.members), "+".join(sorted(g.methods)), resolved.get(g.id)),
                )
                cur.execute("UPDATE photos SET dup_group_id = %s WHERE id = ANY(%s)", (g.id, g.members))

            cur.execute("SELECT id FROM collections WHERE kind = 'auto'")
            old_auto = {r["id"] for r in cur.fetchall()}
            keep: set[str] = set()
            for ev in events:
                cur.execute("UPDATE photos SET event_id = %s WHERE id = ANY(%s)", (ev.id, ev.photo_ids))
                if len(ev.photo_ids) < config.EVENT_MIN_PHOTOS_FOR_COLLECTION:
                    continue
                keep.add(ev.id)
                cur.execute(
                    """INSERT INTO collections (id, name, kind, cover_photo_id, start_at, end_at, place)
                       VALUES (%s, %s, 'auto', %s, %s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, cover_photo_id = EXCLUDED.cover_photo_id,
                         start_at = EXCLUDED.start_at, end_at = EXCLUDED.end_at, place = EXCLUDED.place, updated_at = now()""",
                    (ev.id, ev.name, ev.cover, ev.start, ev.end, ev.place),
                )
                cur.execute("DELETE FROM collection_photos WHERE collection_id = %s", (ev.id,))
                cur.executemany(
                    "INSERT INTO collection_photos (collection_id, photo_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                    [(ev.id, pid) for pid in ev.photo_ids],
                )
            stale = old_auto - keep
            if stale:
                cur.execute("DELETE FROM collections WHERE id = ANY(%s)", (list(stale),))

        # mirror group/event ids into Chroma metadata so searches can filter on them
        group_of = {pid: g.id for g in groups for pid in g.members}
        event_of = {pid: ev.id for ev in events for pid in ev.photo_ids}
        ids = [p["id"] for p in photos if p["id"] in set(vec_ids)]
        self.store.update_metadata(ids, [{"dup_group": group_of.get(i, ""), "event_id": event_of.get(i, "")} for i in ids])
        log.info("regroup done: %d duplicate groups, %d events", len(groups), len(events))
