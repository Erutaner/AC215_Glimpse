from datetime import datetime, timedelta, timezone

import numpy as np
import piexif
from PIL import Image

from app import concepts, quality
from app.exif import read_exif
from app.grouping import find_duplicate_groups, find_events, hamming, haversine_km


def _jpeg_with_exif(path, lat=48.8566, lon=2.3522):
    img = Image.new("RGB", (400, 300), (120, 80, 60))
    exif = piexif.dump({
        "0th": {piexif.ImageIFD.Make: b"Apple", piexif.ImageIFD.Model: b"iPhone 16 Pro"},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2024:05:02 14:03:09", piexif.ExifIFD.OffsetTimeOriginal: b"+02:00",
                 piexif.ExifIFD.FNumber: (178, 100), piexif.ExifIFD.ISOSpeedRatings: 64, piexif.ExifIFD.ExposureTime: (1, 120)},
        "GPS": {piexif.GPSIFD.GPSLatitudeRef: b"N", piexif.GPSIFD.GPSLatitude: ((48, 1), (51, 1), (237600, 10000)),
                piexif.GPSIFD.GPSLongitudeRef: b"E", piexif.GPSIFD.GPSLongitude: ((2, 1), (21, 1), (79200, 10000))},
    })
    img.save(path, "JPEG", exif=exif)


def test_read_exif_roundtrip(tmp_path):
    p = tmp_path / "a.jpg"
    _jpeg_with_exif(p)
    with Image.open(p) as im:
        ex = read_exif(im)
    assert ex.model == "iPhone 16 Pro"
    assert ex.taken_at == datetime(2024, 5, 2, 14, 3, 9, tzinfo=timezone(timedelta(hours=2)))
    assert ex.has_offset
    assert abs(ex.lat - 48.8566) < 1e-3 and abs(ex.lon - 2.3522) < 1e-3
    assert ex.f_number == 1.78 and ex.iso == 64 and abs(ex.exposure_time - 1 / 120) < 1e-6


def test_png_without_exif_is_fine(tmp_path):
    p = tmp_path / "s.png"
    Image.new("RGB", (100, 220), "white").save(p)
    with Image.open(p) as im:
        ex = read_exif(im)
    assert ex.taken_at is None and ex.lat is None and not ex.has_camera


def test_screenshot_heuristic():
    flat = Image.new("RGB", (1170, 2532), "white")
    sig = quality.measure(flat)
    assert quality.looks_like_screenshot(sig, 1170, 2532, has_camera_exif=False)
    assert not quality.looks_like_screenshot(sig, 1170, 2532, has_camera_exif=True)
    noise = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype("uint8"))
    assert not quality.looks_like_screenshot(quality.measure(noise), 400, 300, has_camera_exif=False)


def test_quality_prefers_sharp_bright_images():
    rng = np.random.default_rng(1)
    sharp = Image.fromarray((rng.random((300, 400, 3)) * 255).astype("uint8"))
    dark = Image.fromarray((rng.random((300, 400, 3)) * 40).astype("uint8"))
    assert quality.combined_quality(quality.measure(sharp), 6.0) > quality.combined_quality(quality.measure(dark), 6.0)


def test_concept_tagging_shapes():
    rng = np.random.default_rng(0)
    text = rng.standard_normal((len(concepts.VOCABULARY), 8)).astype("float32")
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    img = text[:2] + 0.01
    out = concepts.tag(img, text)
    assert len(out) == 2
    tags, scores, shot = out[0]
    assert tags[0] == concepts.label(concepts.VOCABULARY[0])
    assert 0 <= shot <= 1


def _photo(i, t, phash, q=0.5, lat=37.77, lon=-122.42, shot=False):
    return {"id": f"p{i}", "taken_at": t, "lat": lat, "lon": lon, "phash": phash, "dhash": None, "quality": q,
            "is_screenshot": shot, "place": "SF", "city": "San Francisco", "country": "United States", "dup_group_id": None}


def test_duplicate_groups_and_best_pick():
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    photos = [
        _photo(1, t0, "ffffffffffffffff", q=0.9),
        _photo(2, t0 + timedelta(seconds=3), "fffffffffffffffe", q=0.4),   # burst frame of p1
        _photo(3, t0 + timedelta(days=5), "0000000000000000", q=0.7),      # unrelated
    ]
    v1 = np.array([1.0, 0.0, 0.0], dtype="float32")
    vectors = np.stack([v1, v1 * 0.99 + np.array([0, 0.14, 0], dtype="float32"), np.array([0, 0, 1.0], dtype="float32")])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    groups = find_duplicate_groups(photos, ["p1", "p2", "p3"], vectors)
    assert len(groups) == 1
    assert set(groups[0].members) == {"p1", "p2"} and groups[0].best == "p1"
    assert hamming(0xFF, 0xFE) == 1


def test_events_split_on_time_and_place():
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    photos = [_photo(i, t0 + timedelta(hours=i), "0") for i in range(6)]                     # same day at home
    photos += [_photo(10 + i, t0 + timedelta(days=10, hours=i), "0", lat=48.85, lon=2.35) for i in range(5)]   # Paris later
    events = find_events(photos)
    assert len(events) == 2
    assert [len(e.photo_ids) for e in events] == [6, 5]
    assert haversine_km(37.77, -122.42, 48.85, 2.35) > 8000
