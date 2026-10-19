"""Unsplash Lite dataset access: download/extract the TSVs, load photo rows
and per-photo keywords, parse the EXIF-ish columns."""

from __future__ import annotations

import csv
import logging
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import requests

from . import config

log = logging.getLogger("glimpse.collector.unsplash")
csv.field_size_limit(10**9)


@dataclass
class SourcePhoto:
    id: str
    url: str
    image_url: str
    width: int
    height: int
    description: str          # ai_description
    photographer: str
    camera_make: str
    camera_model: str
    iso: int | None
    f_number: float | None
    exposure_time: float | None   # seconds
    focal_length: float | None    # mm
    lat: float
    lon: float
    city: str
    country: str
    keywords: list[str]


def ensure_dataset() -> Path:
    """Make sure photos.tsv000 / keywords.tsv000 exist in the cache."""
    photos = config.UNSPLASH_DIR / "photos.tsv000"
    if photos.exists() and (config.UNSPLASH_DIR / "keywords.tsv000").exists():
        return config.UNSPLASH_DIR
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = config.CACHE_DIR / "unsplash-research-dataset-lite-latest.zip"
    if not zip_path.exists():
        log.info("downloading Unsplash Lite dataset (~320 MB) to %s", zip_path)
        with requests.get(config.UNSPLASH_ZIP_URL, stream=True, timeout=120, allow_redirects=True) as r:
            r.raise_for_status()
            tmp = zip_path.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            tmp.replace(zip_path)
    config.UNSPLASH_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in config.UNSPLASH_TSV_MEMBERS:
            if member in z.namelist():
                z.extract(member, config.UNSPLASH_DIR)
    return config.UNSPLASH_DIR


def _f(s: str | None) -> float | None:
    s = (s or "").strip()
    if not s:
        return None
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            return float(Fraction(int(float(num)), int(float(den))))
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def _i(s: str | None) -> int | None:
    v = _f(s)
    return int(round(v)) if v is not None else None


def load_keywords(path: Path, wanted: set[str] | None = None, per_photo: int = 15) -> dict[str, list[str]]:
    """Top keywords per photo, best AI confidence first, user suggestions kept."""
    scored: dict[str, list[tuple[float, str]]] = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pid = row["photo_id"]
            if wanted is not None and pid not in wanted:
                continue
            kw = (row.get("keyword") or "").strip().lower()
            if not kw:
                continue
            conf = _f(row.get("ai_service_1_confidence")) or 0.0
            if (row.get("suggested_by_user") or "").strip() == "t":
                conf = max(conf, 60.0)
            if conf >= 50.0:
                scored[pid].append((conf, kw))
    out: dict[str, list[str]] = {}
    for pid, items in scored.items():
        items.sort(key=lambda x: -x[0])
        seen: list[str] = []
        for _, kw in items:
            if kw not in seen:
                seen.append(kw)
            if len(seen) >= per_photo:
                break
        out[pid] = seen
    return out


def load_photos(dataset_dir: Path) -> list[SourcePhoto]:
    """Rows with GPS, a camera model, an AI description and a decent size."""
    rows: list[dict] = []
    with open(dataset_dir / "photos.tsv000", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rows.append(row)
    log.info("Unsplash Lite: %d photo rows", len(rows))

    usable_rows = []
    for r in rows:
        try:
            lat, lon = float(r["photo_location_latitude"]), float(r["photo_location_longitude"])
        except (ValueError, KeyError):
            continue
        if not (r.get("exif_camera_model") or "").strip():
            continue
        if not (r.get("ai_description") or "").strip():
            continue
        if int(r.get("photo_width") or 0) < 1000 or int(r.get("photo_height") or 0) < 700:
            continue
        usable_rows.append((r, lat, lon))

    keywords = load_keywords(dataset_dir / "keywords.tsv000", wanted={r["photo_id"] for r, _, _ in usable_rows})

    photos: list[SourcePhoto] = []
    for r, lat, lon in usable_rows:
        first, last = (r.get("photographer_first_name") or "").strip(), (r.get("photographer_last_name") or "").strip()
        photos.append(
            SourcePhoto(
                id=r["photo_id"],
                url=r["photo_url"],
                image_url=r["photo_image_url"],
                width=int(r["photo_width"]),
                height=int(r["photo_height"]),
                description=r["ai_description"].strip(),
                photographer=(f"{first} {last}".strip() or r.get("photographer_username", "")).strip(),
                camera_make=(r.get("exif_camera_make") or "").strip(),
                camera_model=(r.get("exif_camera_model") or "").strip(),
                iso=_i(r.get("exif_iso")),
                f_number=_f(r.get("exif_aperture_value")),
                exposure_time=_f(r.get("exif_exposure_time")),
                focal_length=_f(r.get("exif_focal_length")),
                lat=lat,
                lon=lon,
                city=(r.get("photo_location_city") or "").strip(),
                country=(r.get("photo_location_country") or "").strip(),
                keywords=keywords.get(r["photo_id"], []),
            )
        )
    log.info("usable source photos (GPS + camera + description): %d", len(photos))
    return photos
