"""Unit tests that need no database or model."""

from datetime import datetime, timezone

from app import schemas, serializers
from app.db import PhotoFilter, _epoch
from app.services.chat import CITATION
from app.services.planner import needs_planner


def test_photo_filter_builds_sql_and_chroma_where():
    f = PhotoFilter(year=2025, country="Japan", favorites_only=True, date_from="2025-03-01")
    where, params = f.where()
    assert "p.year = %s" in where and "p.country ILIKE %s" in where and "f.photo_id IS NOT NULL" in where
    assert params[:2] == [2025, "Japan"]
    cw = f.chroma_where()
    assert "$and" in cw
    keys = [list(c.keys())[0] for c in cw["$and"]]
    assert {"deleted", "is_screenshot", "year", "country", "ts"} <= set(keys)
    assert f.needs_sql_postfilter()  # favorites cannot be filtered in Chroma


def test_default_filter_hides_screenshots_and_deleted():
    where, _ = PhotoFilter().where()
    assert "p.deleted_at IS NULL" in where and "NOT p.is_screenshot" in where


def test_epoch_parses_dates():
    assert _epoch("2025-01-01") == int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
    assert _epoch("2025-01-01T12:00:00+02:00") == int(datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc).timestamp())


def test_serializer_labels():
    assert serializers.exposure_label(1 / 120) == "1/120 s"
    assert serializers.exposure_label(2.0) == "2 s"
    assert serializers.camera_label("Apple", "iPhone 16 Pro") == "Apple iPhone 16 Pro"
    assert serializers.camera_label("Canon", "Canon EOS 6D") == "Canon EOS 6D"
    row = {"id": "abc123", "filename": "IMG_0001.jpg", "tags": ["a dog"], "is_screenshot": False, "artist": "Jane (Unsplash)"}
    p = serializers.photo(row)
    assert p.thumb_url == "/media/thumbs/abc123.jpg" and p.attribution == "Jane · Unsplash"


def test_planner_gate():
    assert not needs_planner("a dog on the beach")
    assert needs_planner("snow in Vermont last winter")
    assert needs_planner("how many photos of dogs do I have")
    assert needs_planner("photos from Japan")
    assert needs_planner("iphone photos at night")


def test_citation_regex():
    text = "Here is the hike [photo:0a1b2c3d4e5f] and the lake [photo:ffffff000000]."
    assert CITATION.findall(text) == ["0a1b2c3d4e5f", "ffffff000000"]
    assert CITATION.sub("", text) == "Here is the hike  and the lake ."


def test_search_request_defaults():
    req = schemas.SearchRequest(query="sunset")
    assert req.k == 24 and req.smart and req.filters.include_screenshots is False
