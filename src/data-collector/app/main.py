"""Build the Glimpse photo library.

Output (all under DATA_DIR):
  raw/library/<year>/<month>/IMG_xxxx.jpg   photos with real EXIF (what the app sees)
  raw/library/exports/IMG_xxxx.jpg          byte-identical copies
  raw/library/screenshots/Screenshot_*.png  synthetic phone screenshots
  eval/library_manifest.csv                 ground truth, used ONLY by evaluation
  eval/trips.json                           the fabricated timeline
  eval/collector_summary.json               counts + dataset provenance
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import requests
from PIL import Image

from . import config, gcs, imaging
from .persona import LibraryPlanner, PlannedPhoto, Trip
from .unsplash import ensure_dataset, load_photos

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
log = logging.getLogger("glimpse.collector")


@dataclass
class FileRecord:
    rel_path: str
    kind: str                       # original | variant | copy | screenshot
    variant_kind: str
    base_rel_path: str
    planned: PlannedPhoto | None
    taken_at: datetime | None
    width: int
    height: int


def config_fingerprint(photos_tsv: Path) -> str:
    h = hashlib.sha256()
    h.update(f"seed={config.SEED};target={config.TARGET_PHOTOS};trips={len(config.TRIPS)};".encode())
    h.update(f"variants={config.VARIANT_BASES};copies={config.EXACT_COPIES};shots={config.SCREENSHOTS};".encode())
    h.update(str(photos_tsv.stat().st_size).encode())
    return h.hexdigest()[:16]


def already_done(fingerprint: str) -> bool:
    if not config.DONE_MARKER.exists():
        return False
    try:
        marker = json.loads(config.DONE_MARKER.read_text())
    except json.JSONDecodeError:
        return False
    n_files = sum(1 for p in config.LIBRARY_DIR.rglob("*") if p.is_file() and not p.name.startswith("."))
    if marker.get("fingerprint") == fingerprint and n_files >= marker.get("n_files", 0):
        log.info("library already built (%d files, fingerprint %s); nothing to do", n_files, fingerprint)
        return True
    return False


def seq_filename(idx: int) -> str:
    return f"IMG_{idx:04d}.jpg"


def clear_collector_output(library_dir: Path) -> None:
    """Remove folders this collector owns (year folders, exports, screenshots)
    so a rebuild never leaves stale files. User uploads live elsewhere."""
    if not library_dir.exists():
        return
    for child in library_dir.iterdir():
        if child.is_dir() and (child.name.isdigit() or child.name in ("exports", "screenshots")):
            shutil.rmtree(child)
    for stale in (config.DONE_MARKER,):
        stale.unlink(missing_ok=True)


def write_manifest(records: list[FileRecord], trips: list[Trip]) -> None:
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "rel_path", "kind", "variant_kind", "base_rel_path", "unsplash_id", "unsplash_url", "photographer",
        "taken_at", "tz_offset_hours", "lat", "lon", "gps_fabricated", "city", "country", "trip_id", "trip_name",
        "camera_make", "camera_model", "iso", "f_number", "exposure_time", "focal_length",
        "width", "height", "is_screenshot", "description", "keywords",
    ]
    with open(config.EVAL_DIR / "library_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            p = r.planned
            row = {
                "rel_path": r.rel_path, "kind": r.kind, "variant_kind": r.variant_kind, "base_rel_path": r.base_rel_path,
                "taken_at": r.taken_at.isoformat() if r.taken_at else "", "width": r.width, "height": r.height,
                "is_screenshot": r.kind == "screenshot",
            }
            if p is not None:
                row.update({
                    "unsplash_id": p.source.id, "unsplash_url": p.source.url, "photographer": p.source.photographer,
                    "tz_offset_hours": p.tz_offset_hours,
                    "lat": "" if p.lat is None else round(p.lat, 6), "lon": "" if p.lon is None else round(p.lon, 6),
                    "gps_fabricated": p.gps_fabricated, "city": p.place_city, "country": p.place_country,
                    "trip_id": p.trip.id, "trip_name": p.trip.name,
                    "camera_make": p.camera_make, "camera_model": p.camera_model, "iso": p.iso,
                    "f_number": round(p.f_number, 2), "exposure_time": round(p.exposure_time, 6),
                    "focal_length": round(p.focal_length, 2),
                    "description": p.source.description, "keywords": "|".join(p.source.keywords),
                })
            w.writerow(row)
    with open(config.EVAL_DIR / "trips.json", "w", encoding="utf-8") as f:
        json.dump(
            [
                {"id": t.id, "name": t.name, "kind": t.kind, "city": t.city, "country": t.country,
                 "start": t.start.isoformat(), "end": t.end.isoformat(), "n_photos": len(t.photos)}
                for t in trips
            ],
            f, indent=2, ensure_ascii=False,
        )


def try_download_prebuilt() -> bool:
    """If the team bucket is readable (public or with credentials), fetch the
    prebuilt library instead of rebuilding it: byte-identical, no Unsplash dependency."""
    if not config.GCS_BUCKET or config.DONE_MARKER.exists():
        return False
    base = f"https://storage.googleapis.com/{config.GCS_BUCKET}/{config.GCS_PREFIX}"
    try:
        r = requests.get(f"{base}/.index.json", timeout=30)
        if r.status_code != 200:
            log.info("no prebuilt library readable at %s (HTTP %s); building it", base, r.status_code)
            return False
        index = r.json()
    except Exception as e:
        log.info("prebuilt library not reachable (%s); building it", e)
        return False
    files = index.get("files", [])
    log.info("downloading prebuilt library: %d files from %s", len(files), base)
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

    def _get(rel: str) -> bool:
        dst = config.LIBRARY_DIR / rel
        if dst.exists():
            return True
        try:
            resp = requests.get(f"{base}/{rel}", timeout=120)
            resp.raise_for_status()
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(resp.content)
            return True
        except Exception as e:
            log.warning("download failed %s: %s", rel, e)
            return False

    with ThreadPoolExecutor(max_workers=config.DOWNLOAD_WORKERS) as ex:
        ok = sum(ex.map(_get, files))
    if ok != len(files):
        log.warning("prebuilt download incomplete (%d/%d); falling back to a rebuild", ok, len(files))
        return False
    # ground truth for the evaluation container
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("library_manifest.csv", "trips.json", "collector_summary.json"):
        try:
            resp = requests.get(f"https://storage.googleapis.com/{config.GCS_BUCKET}/library/eval/{name}", timeout=60)
            if resp.status_code == 200:
                (config.EVAL_DIR / name).write_bytes(resp.content)
        except Exception:
            pass
    log.info("prebuilt library in place (%d files)", ok)
    return True


def main() -> int:
    t0 = time.time()
    if try_download_prebuilt():
        return 0
    dataset_dir = ensure_dataset()
    fingerprint = config_fingerprint(dataset_dir / "photos.tsv000")
    if already_done(fingerprint):
        return 0

    rng = random.Random(config.SEED)
    photos = load_photos(dataset_dir)
    planner = LibraryPlanner(photos, config.TARGET_PHOTOS, config.SEED)
    trips = planner.plan_trips()
    planner.fill_trips(trips)
    n_trip = sum(len(t.photos) for t in trips)
    home = planner.plan_home(trips, max(40, config.TARGET_PHOTOS - n_trip))
    all_trips = trips + [home]
    for t in all_trips:
        log.info("%-8s %-28s %s → %s  %3d photos", t.id, t.name, t.start, t.end, len(t.photos))
    planned: list[PlannedPhoto] = sorted((p for t in all_trips for p in t.photos), key=lambda p: p.taken_at)
    log.info("planned %d photos across %d trips + home", len(planned), len(trips))

    # ---- plan every file first (no pixels in memory yet) -------------------------
    @dataclass
    class Pending:
        planned: PlannedPhoto
        taken_at: datetime
        kind: str
        variant_kind: str
        base: "Pending | None"
        rel_path: str = ""
        width: int = 0
        height: int = 0
        ok: bool = False

    pending: list[Pending] = [Pending(p, p.taken_at, "original", "", None) for p in planned]
    trip_originals = [x for x in pending if x.planned.trip.kind != "home"]
    bases = rng.sample(trip_originals, min(config.VARIANT_BASES, len(trip_originals)))
    for base in bases:
        kinds = rng.sample(config.VARIANT_KINDS, rng.choice([1, 1, 2, 2, 3]))
        offset = 0
        for kind in kinds:
            lo, hi = config.VARIANT_DELAY_SECONDS[kind]
            offset += rng.randint(lo, hi)
            pending.append(Pending(base.planned, base.taken_at + timedelta(seconds=offset), "variant", kind, base))
    pending.sort(key=lambda x: x.taken_at)
    for idx, item in enumerate(pending, 1):
        item.rel_path = f"{item.taken_at.year}/{item.taken_at.month:02d}/{seq_filename(idx)}"

    # ---- download + write in bounded chunks (memory stays ~chunk-sized) ----------
    clear_collector_output(config.LIBRARY_DIR)
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    variant_rng = random.Random(config.SEED + 1)

    def _dl(item: Pending) -> tuple[Pending, Image.Image | None]:
        try:
            return item, imaging.download(item.planned.source.image_url)
        except Exception as e:
            log.warning("download failed %s: %s", item.planned.source.id, e)
            return item, None

    def _write(item: Pending, img: Image.Image) -> None:
        w, h = img.size
        software = None if item.planned.camera_make != "Apple" else "18.1"
        exif = imaging.build_exif(item.planned, item.taken_at, w, h, software)
        imaging.save_jpeg(img, config.LIBRARY_DIR / item.rel_path, exif)
        item.width, item.height, item.ok = w, h, True

    chunk_size = config.DOWNLOAD_WORKERS * 3
    with ThreadPoolExecutor(max_workers=config.DOWNLOAD_WORKERS) as ex:
        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            downloaded = dict((it.planned.source.id, img) for it, img in ex.map(_dl, [it for it in chunk if it.kind == "original"]))
            for item in chunk:                       # in time order: a variant's base is always earlier
                if item.kind == "original":
                    img = downloaded.get(item.planned.source.id)
                    if img is None:
                        failed.append(item.planned.source.id)
                        continue
                    _write(item, img)
                else:
                    if not item.base or not item.base.ok:
                        continue
                    with Image.open(config.LIBRARY_DIR / item.base.rel_path) as base_img:
                        v = imaging.make_variant(base_img.convert("RGB"), item.variant_kind, variant_rng)
                    _write(item, v.image)
            done = min(start + chunk_size, len(pending))
            if done % 100 < chunk_size or done == len(pending):
                log.info("wrote %d/%d files", done, len(pending))
    records: list[FileRecord] = [
        FileRecord(it.rel_path, it.kind, it.variant_kind, it.base.rel_path if it.base else "", it.planned, it.taken_at, it.width, it.height)
        for it in pending if it.ok
    ]
    log.info("wrote %d files (%d downloads failed)", len(records), len(failed))

    # ---- byte-identical copies ------------------------------------------------
    originals = [r for r in records if r.kind == "original"]
    for r in rng.sample(originals, min(config.EXACT_COPIES, len(originals))):
        src = config.LIBRARY_DIR / r.rel_path
        rel = f"exports/{Path(r.rel_path).name}"
        dst = config.LIBRARY_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        shutil.copystat(src, dst)
        records.append(FileRecord(rel, "copy", "", r.rel_path, r.planned, r.taken_at, r.width, r.height))

    # ---- screenshots --------------------------------------------------------------
    kinds = ["chat", "settings", "map", "notes", "weather"]
    for i in range(config.SCREENSHOTS):
        day = config.TIMELINE_START + timedelta(days=rng.randint(0, (config.TIMELINE_END - config.TIMELINE_START).days))
        when = datetime(day.year, day.month, day.day, rng.randint(8, 23), rng.randint(0, 59), rng.randint(0, 59))
        img = imaging.render_screenshot(kinds[i % len(kinds)], rng, when)
        ext = "jpg" if i % 5 == 4 else "png"
        rel = f"screenshots/Screenshot_{when.strftime('%Y-%m-%d_%H%M%S')}.{ext}"
        path = config.LIBRARY_DIR / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if ext == "png":
            img.save(path, format="PNG", optimize=True)
        else:
            img.save(path, format="JPEG", quality=85)
        ts = when.timestamp()
        os.utime(path, (ts, ts))
        records.append(FileRecord(rel, "screenshot", kinds[i % len(kinds)], "", None, when, img.width, img.height))

    write_manifest(records, all_trips)

    # ---- upload + marker ------------------------------------------------------------
    n_files = len(records)
    (config.LIBRARY_DIR / ".index.json").write_text(json.dumps({"files": sorted(r.rel_path for r in records) + [".collector-done.json"], "n_files": n_files}))
    summary = {
        "fingerprint": fingerprint,
        "seed": config.SEED,
        "n_files": n_files,
        "n_originals": sum(1 for r in records if r.kind == "original"),
        "n_variants": sum(1 for r in records if r.kind == "variant"),
        "n_copies": sum(1 for r in records if r.kind == "copy"),
        "n_screenshots": sum(1 for r in records if r.kind == "screenshot"),
        "n_trips": len(trips),
        "n_download_failed": len(failed),
        "gcs_bucket": config.GCS_BUCKET,
        "source_dataset": "Unsplash Lite research dataset (https://unsplash.com/data), photos.tsv000 size "
                          f"{(dataset_dir / 'photos.tsv000').stat().st_size} bytes",
        "took_seconds": round(time.time() - t0, 1),
    }
    config.DONE_MARKER.write_text(json.dumps(summary, indent=2))
    (config.EVAL_DIR / "collector_summary.json").write_text(json.dumps(summary, indent=2))
    uploaded = gcs.upload_tree(config.LIBRARY_DIR, config.GCS_BUCKET, config.GCS_PREFIX)
    uploaded += gcs.upload_tree(config.EVAL_DIR, config.GCS_BUCKET, "library/eval")
    summary["uploaded_to_gcs"] = uploaded
    log.info("done: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
