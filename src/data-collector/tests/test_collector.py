import random
from datetime import date, datetime, timezone

import piexif
from PIL import Image

from app import config, imaging
from app.persona import LibraryPlanner, PlannedPhoto, Trip, tz_offset_for
from app.unsplash import SourcePhoto


def _src(i: int, city="Paris", country="France", lat=48.85, lon=2.35) -> SourcePhoto:
    return SourcePhoto(id=f"p{i}", url=f"https://unsplash.com/photos/p{i}", image_url="https://images.unsplash.com/x",
                       width=2000, height=1500, description="a street at night", photographer="Someone",
                       camera_make="Canon", camera_model="Canon EOS 6D", iso=200, f_number=2.8, exposure_time=1 / 200,
                       focal_length=35.0, lat=lat, lon=lon, city=city, country=country, keywords=["street", "night"])


def test_tz_offset_from_longitude():
    assert tz_offset_for(2.35) == 0
    assert tz_offset_for(-122.4) == -8
    assert tz_offset_for(139.7) == 9


def test_planner_schedules_trips_without_overlap():
    pool = [_src(i) for i in range(60)] + [_src(100 + i, "London", "United Kingdom", 51.5, -0.1) for i in range(60)]
    planner = LibraryPlanner(pool, target=80, seed=1)
    trips = planner.plan_trips()
    assert trips, "expected at least one trip"
    for a in trips:
        assert config.TIMELINE_START <= a.start <= a.end <= config.TIMELINE_END
        for b in trips:
            if a is not b:
                assert a.end < b.start or b.end < a.start
    planner.fill_trips(trips)
    for t in trips:
        assert len(t.photos) >= 14
        assert all(t.start <= p.taken_at.date() <= t.end for p in t.photos)


def test_exif_roundtrip(tmp_path):
    trip = Trip(id="trip-01", name="Paris", kind="city", country="France", city="Paris", start=date(2024, 5, 1), end=date(2024, 5, 4))
    p = PlannedPhoto(source=_src(1), trip=trip, taken_at=datetime(2024, 5, 2, 14, 3, 9, tzinfo=timezone.utc), tz_offset_hours=1,
                     camera_make="Apple", camera_model="iPhone 16 Pro", lens="back camera", iso=64, f_number=1.78,
                     exposure_time=1 / 120, focal_length=6.86, lat=48.8566, lon=2.3522, gps_fabricated=False,
                     place_city="Paris", place_country="France")
    img = Image.new("RGB", (640, 480), (90, 120, 200))
    path = tmp_path / "IMG_0001.jpg"
    imaging.save_jpeg(img, path, imaging.build_exif(p, p.taken_at, 640, 480))
    exif = piexif.load(str(path))
    assert exif["Exif"][piexif.ExifIFD.DateTimeOriginal] == b"2024:05:02 14:03:09"
    assert exif["Exif"][piexif.ExifIFD.OffsetTimeOriginal] == b"+01:00"
    assert exif["0th"][piexif.ImageIFD.Model] == b"iPhone 16 Pro"
    lat = exif["GPS"][piexif.GPSIFD.GPSLatitude]
    assert lat[0][0] == 48 and lat[1][0] == 51


def test_variants_keep_size():
    base = Image.new("RGB", (400, 300), (10, 200, 30))
    rng = random.Random(0)
    for kind in config.VARIANT_KINDS:
        v = imaging.make_variant(base, kind, rng)
        assert v.image.size == (400, 300)
        assert v.seconds_after >= 1


def test_screenshot_renders():
    img = imaging.render_screenshot("chat", random.Random(3), datetime(2025, 1, 2, 9, 41))
    assert img.size[1] > img.size[0]
