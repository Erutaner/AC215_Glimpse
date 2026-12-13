"""Tests for the collector's I/O paths: the Unsplash TSV loader, the Cloud Storage
upload, image download and screenshots, the persona's home photos and scheduling
fallback, and a full main() run on a tiny fake dataset.

No network: requests.get and google.cloud.storage are replaced with fakes, and the
dataset is a few rows written to a temp folder."""

from __future__ import annotations

import csv
import io
import json
import os
import random
import sys
import types
import zipfile
from datetime import date, datetime, timezone

import piexif
import pytest
from PIL import Image

from app import config, gcs, imaging, unsplash
from app import main as main_mod
from app.persona import LibraryPlanner, PlannedPhoto, Trip, _camera_exposure
from app.unsplash import SourcePhoto

PHOTO_FIELDS = [
    "photo_id", "photo_url", "photo_image_url", "photo_width", "photo_height", "ai_description",
    "photographer_first_name", "photographer_last_name", "photographer_username",
    "exif_camera_make", "exif_camera_model", "exif_iso", "exif_aperture_value", "exif_exposure_time",
    "exif_focal_length", "photo_location_latitude", "photo_location_longitude",
    "photo_location_city", "photo_location_country",
]
KEYWORD_FIELDS = ["photo_id", "keyword", "ai_service_1_confidence", "suggested_by_user"]


def write_tsv(path, fields, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def photo_row(pid, city="Paris", country="France", lat="48.85", lon="2.35", **extra):
    row = {
        "photo_id": pid, "photo_url": f"https://unsplash.com/photos/{pid}",
        "photo_image_url": f"https://images.unsplash.com/{pid}", "photo_width": "2000", "photo_height": "1500",
        "ai_description": "a street at night", "photographer_first_name": "Ann", "photographer_last_name": "Lee",
        "photographer_username": "annlee", "exif_camera_make": "Canon", "exif_camera_model": "Canon EOS 6D",
        "exif_iso": "200", "exif_aperture_value": "2.8", "exif_exposure_time": "1/200", "exif_focal_length": "35.0",
        "photo_location_latitude": lat, "photo_location_longitude": lon,
        "photo_location_city": city, "photo_location_country": country,
    }
    row.update(extra)
    return row


def src(i, city="Paris", country="France", lat=48.85, lon=2.35, keywords=("street", "night"), model="Canon EOS 6D"):
    return SourcePhoto(id=f"p{i}", url=f"https://unsplash.com/photos/p{i}", image_url=f"https://images.unsplash.com/p{i}",
                       width=2000, height=1500, description="a street at night", photographer="Someone",
                       camera_make="Canon", camera_model=model, iso=200, f_number=2.8, exposure_time=1 / 200,
                       focal_length=35.0, lat=lat, lon=lon, city=city, country=country, keywords=list(keywords))


def jpeg_bytes(size=(64, 48), color=(200, 120, 40)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeResponse:
    def __init__(self, status=200, content=b"", payload=None):
        self.status_code, self.content, self.payload = status, content, payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload

    def iter_content(self, chunk_size):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i : i + chunk_size]


# ---- Unsplash dataset ---------------------------------------------------------------------


def test_number_parsing():
    assert unsplash._f("1/200") == pytest.approx(0.005)
    assert unsplash._f(" 2.8 ") == 2.8
    assert unsplash._f("") is None and unsplash._f(None) is None
    assert unsplash._f("fast") is None and unsplash._f("1/0") is None
    assert unsplash._i("199.6") == 200 and unsplash._i("") is None


def test_load_keywords_ranks_and_filters(tmp_path):
    path = tmp_path / "keywords.tsv000"
    write_tsv(path, KEYWORD_FIELDS, [
        {"photo_id": "a", "keyword": "Street", "ai_service_1_confidence": "90"},
        {"photo_id": "a", "keyword": "night", "ai_service_1_confidence": "70"},
        {"photo_id": "a", "keyword": "street", "ai_service_1_confidence": "60"},
        {"photo_id": "a", "keyword": "blurry", "ai_service_1_confidence": "20"},
        {"photo_id": "a", "keyword": "paris", "ai_service_1_confidence": "", "suggested_by_user": "t"},
        {"photo_id": "a", "keyword": "", "ai_service_1_confidence": "99"},
        {"photo_id": "b", "keyword": "beach", "ai_service_1_confidence": "95"},
    ])
    out = unsplash.load_keywords(path)
    assert out["a"] == ["street", "night", "paris"]
    assert unsplash.load_keywords(path, wanted={"b"}) == {"b": ["beach"]}
    assert unsplash.load_keywords(path, per_photo=1)["a"] == ["street"]


def test_load_photos_keeps_usable_rows(tmp_path):
    write_tsv(tmp_path / "photos.tsv000", PHOTO_FIELDS, [
        photo_row("ok1"),
        photo_row("ok2", photographer_first_name="", photographer_last_name="", exif_iso="", exif_exposure_time="1/0"),
        photo_row("nogps", lat="", lon=""),
        photo_row("nocam", exif_camera_model=""),
        photo_row("nodesc", ai_description=" "),
        photo_row("small", photo_width="800"),
    ])
    write_tsv(tmp_path / "keywords.tsv000", KEYWORD_FIELDS, [
        {"photo_id": "ok1", "keyword": "street", "ai_service_1_confidence": "80"},
        {"photo_id": "nocam", "keyword": "dog", "ai_service_1_confidence": "80"},
    ])
    photos = unsplash.load_photos(tmp_path)
    assert [p.id for p in photos] == ["ok1", "ok2"]
    first, second = photos
    assert first.photographer == "Ann Lee" and first.keywords == ["street"]
    assert first.exposure_time == pytest.approx(0.005) and first.iso == 200 and first.lat == 48.85
    assert second.photographer == "annlee" and second.iso is None and second.exposure_time is None
    assert second.keywords == []


@pytest.fixture
def dataset_dirs(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setattr(config, "CACHE_DIR", cache)
    monkeypatch.setattr(config, "UNSPLASH_DIR", cache / "unsplash-lite")
    return cache


def test_ensure_dataset_downloads_and_extracts(dataset_dirs, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("photos.tsv000", "photo_id\n")
        z.writestr("keywords.tsv000", "photo_id\tkeyword\n")
        z.writestr("TERMS.md", "terms")
        z.writestr("other.txt", "not extracted")
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(content=buf.getvalue())

    monkeypatch.setattr(unsplash.requests, "get", fake_get)
    out = unsplash.ensure_dataset()
    assert out == config.UNSPLASH_DIR
    assert (out / "photos.tsv000").exists() and (out / "TERMS.md").exists()
    assert not (out / "other.txt").exists()
    assert calls == [config.UNSPLASH_ZIP_URL]

    # second call: files are cached, no download
    assert unsplash.ensure_dataset() == config.UNSPLASH_DIR
    assert len(calls) == 1


def test_ensure_dataset_reuses_downloaded_zip(dataset_dirs, monkeypatch):
    dataset_dirs.mkdir(parents=True)
    with zipfile.ZipFile(dataset_dirs / "unsplash-research-dataset-lite-latest.zip", "w") as z:
        z.writestr("photos.tsv000", "photo_id\n")
    monkeypatch.setattr(unsplash.requests, "get", lambda *a, **k: pytest.fail("should not download"))
    assert (unsplash.ensure_dataset() / "photos.tsv000").exists()


# ---- Cloud Storage upload -------------------------------------------------------------------


@pytest.fixture
def fake_storage(monkeypatch):
    storage = types.ModuleType("google.cloud.storage")
    try:
        import google.cloud as cloud
    except ImportError:
        google = types.ModuleType("google")
        cloud = types.ModuleType("google.cloud")
        google.cloud = cloud
        monkeypatch.setitem(sys.modules, "google", google)
        monkeypatch.setitem(sys.modules, "google.cloud", cloud)
    monkeypatch.setattr(cloud, "storage", storage, raising=False)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", storage)
    return storage


class FakeBucket:
    def __init__(self):
        self.uploaded = []

    def reload(self):
        pass

    def blob(self, name):
        bucket = self
        return types.SimpleNamespace(upload_from_filename=lambda path: bucket.uploaded.append((name, path)))


def test_configure_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
    gcs.configure_credentials()
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ
    key = tmp_path / "key.json"
    key.write_text("{}")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(key))
    gcs.configure_credentials()
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(key)


def test_upload_tree_skips_existing_blobs(tmp_path, fake_storage):
    root = tmp_path / "library"
    (root / "2024" / "05").mkdir(parents=True)
    for rel in ("2024/05/IMG_0001.jpg", "2024/05/IMG_0002.jpg", ".DS_Store"):
        (root / rel).write_bytes(b"x")
    bucket = FakeBucket()

    class Client:
        def bucket(self, name):
            assert name == "glimpse-test"
            return bucket

        def list_blobs(self, name, prefix):
            assert prefix == "library/raw/"
            return [types.SimpleNamespace(name="library/raw/2024/05/IMG_0001.jpg")]

    fake_storage.Client = Client
    assert gcs.upload_tree(root, "glimpse-test", "library/raw") == 1
    assert [name for name, _ in bucket.uploaded] == ["library/raw/2024/05/IMG_0002.jpg"]


def test_upload_tree_without_bucket_or_credentials(tmp_path, fake_storage):
    assert gcs.upload_tree(tmp_path, "", "library/raw") == 0

    def no_credentials():
        raise RuntimeError("could not find default credentials")

    fake_storage.Client = no_credentials
    assert gcs.upload_tree(tmp_path, "glimpse-test", "library/raw") == 0


# ---- imaging --------------------------------------------------------------------------------


def test_download_resizes_and_retries(monkeypatch):
    monkeypatch.setattr(imaging.time, "sleep", lambda s: None)
    seen = []

    def fake_get(url, timeout, headers):
        seen.append(url)
        if len(seen) == 1:
            return FakeResponse(status=503)
        return FakeResponse(content=jpeg_bytes((400, 200)))

    monkeypatch.setattr(imaging.requests, "get", fake_get)
    img = imaging.download("https://images.unsplash.com/p1", max_side=100)
    assert img.size == (100, 50) and img.mode == "RGB"
    assert seen[0].startswith("https://images.unsplash.com/p1?w=100")

    monkeypatch.setattr(imaging.requests, "get", lambda url, timeout, headers: FakeResponse(content=b"not an image"))
    with pytest.raises(RuntimeError, match="download failed"):
        imaging.download("https://images.unsplash.com/p2", retries=2)


@pytest.mark.parametrize("kind", ["chat", "settings", "map", "notes", "weather"])
def test_every_screenshot_kind_renders(kind):
    for seed in (1, 2, 5):
        img = imaging.render_screenshot(kind, random.Random(seed), datetime(2025, 1, 2, 21, 7))
        assert img.height > img.width


def test_unknown_variant_kind_is_rejected():
    with pytest.raises(ValueError):
        imaging.make_variant(Image.new("RGB", (50, 40)), "sepia", random.Random(0))


def test_exif_without_gps_or_lens_southern_hemisphere(tmp_path):
    trip = Trip(id="trip-01", name="Cape Town", kind="city", country="South Africa", city="Cape Town",
                start=date(2024, 1, 1), end=date(2024, 1, 5))
    base = dict(source=src(1), trip=trip, taken_at=datetime(2024, 1, 2, 9, 0, tzinfo=timezone.utc), tz_offset_hours=-3,
                camera_make="Canon", camera_model="Canon EOS 6D", lens=None, iso=100, f_number=4.0,
                exposure_time=1 / 500, focal_length=35.0, gps_fabricated=False, place_city="Cape Town",
                place_country="South Africa")
    south = PlannedPhoto(lat=-33.92, lon=-18.42, **base)
    exif = piexif.load(imaging.build_exif(south, south.taken_at, 64, 48, software="18.1"))
    assert exif["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"S" and exif["GPS"][piexif.GPSIFD.GPSLongitudeRef] == b"W"
    assert exif["Exif"][piexif.ExifIFD.OffsetTimeOriginal] == b"-03:00"
    assert exif["0th"][piexif.ImageIFD.Software] == b"18.1"
    assert piexif.ExifIFD.LensModel not in exif["Exif"]
    nowhere = PlannedPhoto(lat=None, lon=None, **base)
    assert imaging.build_exif(nowhere, nowhere.taken_at, 64, 48) and not piexif.load(
        imaging.build_exif(nowhere, nowhere.taken_at, 64, 48))["GPS"]


# ---- persona: home photos, exposure fallbacks and the scheduling fallback ---------------------


def test_plan_home_uses_home_city_then_everyday_photos():
    pool = [src(i, "San Francisco", "United States", 37.77, -122.42) for i in range(5)]
    pool += [src(100 + i, "Paris", "France", keywords=("coffee", "food")) for i in range(10)]
    pool += [src(200 + i, "Paris", "France", keywords=("mountain",)) for i in range(5)]
    planner = LibraryPlanner(pool, target=20, seed=3)
    home = planner.plan_home([], 12)
    assert home.kind == "home" and len(home.photos) == 12
    assert {p.source.city for p in home.photos} == {"San Francisco", "Paris"}
    assert all(p.place_city == config.HOME_CITY for p in home.photos)
    assert any(p.gps_fabricated for p in home.photos) and not all(p.gps_fabricated for p in home.photos)
    assert all(config.TIMELINE_START <= p.taken_at.date() <= config.TIMELINE_END for p in home.photos)


def test_plan_home_without_home_city_rows_uses_default_centre():
    pool = [src(i, "Paris", "France", keywords=("coffee", "dog")) for i in range(6)]
    home = LibraryPlanner(pool, target=6, seed=4).plan_home([], 6)
    located = [p for p in home.photos if p.lat is not None]
    assert located and all(abs(p.lat - 37.7749) < 0.03 for p in located)


def test_camera_exposure_replaces_implausible_values():
    bad = src(1)
    bad.iso, bad.f_number, bad.exposure_time, bad.focal_length = 5, 99.0, 120.0, 1.0
    iso, f, exp, fl = _camera_exposure(random.Random(0), bad)
    assert iso in (100, 200, 400) and f in (2.8, 4.0, 5.6, 8.0)
    assert exp in (1 / 250, 1 / 500, 1 / 125) and fl in (24.0, 35.0, 50.0)


def test_schedule_falls_back_to_first_free_slot(monkeypatch):
    # July trips on a timeline that ends in March can never be placed at random
    monkeypatch.setattr(config, "TIMELINE_START", date(2024, 1, 1))
    monkeypatch.setattr(config, "TIMELINE_END", date(2024, 3, 31))
    monkeypatch.setattr(config, "TRIPS", [
        config.TripSpec("Paris", "France", "Paris", months=(7,), min_photos=3, max_photos=4),
        config.TripSpec("London", "United Kingdom", "London", months=(7,), min_photos=3, max_photos=4),
        config.TripSpec("Tokyo", "Japan", "Tokyo", min_photos=3),
    ])
    pool = [src(i) for i in range(4)] + [src(10 + i, "London", "United Kingdom", 51.5, -0.1) for i in range(4)]
    trips = LibraryPlanner(pool, target=100, seed=0).plan_trips()
    assert [t.id for t in trips] == ["trip-01", "trip-02"]
    first, second = trips
    assert first.start == date(2024, 1, 1)
    assert second.start > first.end


# ---- main: helpers ---------------------------------------------------------------------------


@pytest.fixture
def data_dirs(tmp_path, monkeypatch):
    library = tmp_path / "raw" / "library"
    monkeypatch.setattr(config, "LIBRARY_DIR", library)
    monkeypatch.setattr(config, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(config, "DONE_MARKER", library / ".collector-done.json")
    monkeypatch.setattr(config, "GCS_BUCKET", "")
    return tmp_path


def test_fingerprint_and_done_marker(data_dirs, tmp_path):
    tsv = tmp_path / "photos.tsv000"
    tsv.write_text("photo_id\n")
    fp = main_mod.config_fingerprint(tsv)
    assert len(fp) == 16 and fp == main_mod.config_fingerprint(tsv)
    assert main_mod.seq_filename(7) == "IMG_0007.jpg"

    assert not main_mod.already_done(fp)
    config.LIBRARY_DIR.mkdir(parents=True)
    config.DONE_MARKER.write_text("{not json")
    assert not main_mod.already_done(fp)
    (config.LIBRARY_DIR / "IMG_0001.jpg").write_bytes(b"x")
    config.DONE_MARKER.write_text(json.dumps({"fingerprint": fp, "n_files": 1}))
    assert main_mod.already_done(fp)
    assert not main_mod.already_done("another-config")


def test_clear_collector_output_keeps_user_uploads(data_dirs):
    main_mod.clear_collector_output(config.LIBRARY_DIR)  # missing folder is fine
    for d in ("2024/05", "exports", "screenshots", "uploads"):
        (config.LIBRARY_DIR / d).mkdir(parents=True)
    config.DONE_MARKER.write_text("{}")
    main_mod.clear_collector_output(config.LIBRARY_DIR)
    assert sorted(p.name for p in config.LIBRARY_DIR.iterdir()) == ["uploads"]


def test_prebuilt_library_download(data_dirs, monkeypatch):
    monkeypatch.setattr(config, "GCS_BUCKET", "glimpse-test")
    base = "https://storage.googleapis.com/glimpse-test/library/raw"
    blobs = {
        f"{base}/.index.json": FakeResponse(payload={"files": ["2024/05/IMG_0001.jpg", "exports/IMG_0001.jpg"]}),
        f"{base}/2024/05/IMG_0001.jpg": FakeResponse(content=b"photo"),
        f"{base}/exports/IMG_0001.jpg": FakeResponse(content=b"photo"),
        "https://storage.googleapis.com/glimpse-test/library/eval/trips.json": FakeResponse(content=b"[]"),
        "https://storage.googleapis.com/glimpse-test/library/eval/library_manifest.csv": FakeResponse(status=404),
    }

    def fake_get(url, timeout):
        if url.endswith("collector_summary.json"):
            raise ConnectionError("reset")
        return blobs[url]

    monkeypatch.setattr(main_mod.requests, "get", fake_get)
    assert main_mod.try_download_prebuilt()
    assert (config.LIBRARY_DIR / "exports" / "IMG_0001.jpg").read_bytes() == b"photo"
    assert (config.EVAL_DIR / "trips.json").exists() and not (config.EVAL_DIR / "library_manifest.csv").exists()


def test_prebuilt_library_missing_or_incomplete(data_dirs, monkeypatch):
    assert not main_mod.try_download_prebuilt()  # no bucket configured
    monkeypatch.setattr(config, "GCS_BUCKET", "glimpse-test")
    monkeypatch.setattr(main_mod.requests, "get", lambda url, timeout: FakeResponse(status=403))
    assert not main_mod.try_download_prebuilt()

    def offline(url, timeout):
        raise ConnectionError("offline")

    monkeypatch.setattr(main_mod.requests, "get", offline)
    assert not main_mod.try_download_prebuilt()

    def partial(url, timeout):
        if url.endswith(".index.json"):
            return FakeResponse(payload={"files": ["a.jpg", "b.jpg"]})
        if url.endswith("a.jpg"):
            return FakeResponse(content=b"a")
        return FakeResponse(status=500)

    monkeypatch.setattr(main_mod.requests, "get", partial)
    assert not main_mod.try_download_prebuilt()
    assert (config.LIBRARY_DIR / "a.jpg").exists()


# ---- main: a whole run on a tiny dataset -------------------------------------------------------


def test_main_builds_a_small_library(data_dirs, monkeypatch, tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "photos.tsv000").write_text("photo_id\n")
    pool = [src(i) for i in range(16)]
    pool += [src(100 + i, "London", "United Kingdom", 51.5, -0.1) for i in range(16)]
    pool += [src(200 + i, "San Francisco", "United States", 37.77, -122.42, model="") for i in range(6)]
    monkeypatch.setattr(config, "TRIPS", [
        config.TripSpec("Paris", "France", "Paris", min_photos=14, max_photos=16),
        config.TripSpec("London", "United Kingdom", "London", min_photos=14, max_photos=16),
    ])
    monkeypatch.setattr(config, "TARGET_PHOTOS", 30)
    monkeypatch.setattr(config, "VARIANT_BASES", 6)
    monkeypatch.setattr(config, "EXACT_COPIES", 2)
    monkeypatch.setattr(config, "SCREENSHOTS", 5)
    monkeypatch.setattr(main_mod, "ensure_dataset", lambda: dataset)
    monkeypatch.setattr(main_mod, "load_photos", lambda d: pool)

    def fake_download(url):
        if url.endswith("/p3"):
            raise RuntimeError("HTTP 404")
        return Image.new("RGB", (64, 48), (len(url) * 7 % 255, 90, 160))

    monkeypatch.setattr(imaging, "download", fake_download)
    monkeypatch.setattr(imaging, "render_screenshot", lambda kind, rng, when: Image.new("RGB", (40, 80), "white"))
    uploads = []
    monkeypatch.setattr(gcs, "upload_tree", lambda root, bucket, prefix: uploads.append(prefix) or 0)

    assert main_mod.main() == 0
    summary = json.loads(config.DONE_MARKER.read_text())
    assert summary["n_download_failed"] == 1
    assert summary["n_copies"] == 2 and summary["n_screenshots"] == 5 and summary["n_variants"] >= 1
    assert summary["n_files"] == (summary["n_originals"] + summary["n_variants"] + summary["n_copies"]
                                  + summary["n_screenshots"])
    assert uploads == ["library/raw", "library/eval"]

    with open(config.EVAL_DIR / "library_manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == summary["n_files"]
    originals = [r for r in rows if r["kind"] == "original"]
    assert all((config.LIBRARY_DIR / r["rel_path"]).exists() for r in rows)
    assert {r["camera_make"] for r in originals} >= {"Apple"}
    assert all(r["base_rel_path"] for r in rows if r["kind"] in ("variant", "copy"))
    assert sum(r["rel_path"].endswith(".jpg") for r in rows if r["kind"] == "screenshot") == 1
    exif = piexif.load(str(config.LIBRARY_DIR / originals[0]["rel_path"]))
    assert exif["Exif"][piexif.ExifIFD.DateTimeOriginal]
    trips = json.loads((config.EVAL_DIR / "trips.json").read_text())
    assert [t["kind"] for t in trips] == ["city", "city", "home"]
    index = json.loads((config.LIBRARY_DIR / ".index.json").read_text())
    assert index["n_files"] == summary["n_files"] and ".collector-done.json" in index["files"]

    # a second run with the same configuration does nothing
    monkeypatch.setattr(main_mod, "load_photos", lambda d: pytest.fail("library should not be rebuilt"))
    assert main_mod.main() == 0


def test_main_uses_prebuilt_library_when_available(monkeypatch):
    monkeypatch.setattr(main_mod, "try_download_prebuilt", lambda: True)
    monkeypatch.setattr(main_mod, "ensure_dataset", lambda: pytest.fail("dataset should not be needed"))
    assert main_mod.main() == 0
