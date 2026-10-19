from __future__ import annotations

from fractions import Fraction

from . import schemas


def exposure_label(seconds: float | None) -> str | None:
    if not seconds or seconds <= 0:
        return None
    if seconds >= 1:
        return f"{seconds:g} s"
    return f"1/{int(round(1 / seconds))} s"


def camera_label(make: str | None, model: str | None) -> str | None:
    if not make and not model:
        return None
    if model and make and model.lower().startswith(make.lower()):
        return model
    if make and model:
        make_clean = make.title() if make.isupper() else make
        return f"{make_clean} {model}"
    return model or make


def attribution(row: dict) -> str | None:
    artist = row.get("artist")
    if not artist:
        return None
    return artist.replace(" (Unsplash)", " · Unsplash")


def photo(row: dict) -> schemas.Photo:
    return schemas.Photo(
        id=row["id"],
        filename=row["filename"],
        taken_at=row.get("taken_at"),
        taken_at_source=row.get("taken_at_source"),
        year=row.get("year"),
        month=row.get("month"),
        place=row.get("place"),
        city=row.get("city"),
        country=row.get("country"),
        camera=camera_label(row.get("camera_make"), row.get("camera_model")),
        lens=row.get("lens"),
        iso=row.get("iso"),
        f_number=row.get("f_number"),
        exposure=exposure_label(row.get("exposure_time")),
        focal_length=row.get("focal_length"),
        width=row.get("width"),
        height=row.get("height"),
        is_screenshot=bool(row.get("is_screenshot")),
        quality=row.get("quality"),
        aesthetic=row.get("aesthetic"),
        sharpness=row.get("sharpness"),
        tags=list(row.get("tags") or []),
        tag_scores=list(row.get("tag_scores") or []),
        dup_group_id=row.get("dup_group_id"),
        event_id=row.get("event_id"),
        favorite=bool(row.get("favorite")),
        deleted=row.get("deleted_at") is not None,
        attribution=attribution(row),
        thumb_url=f"/media/thumbs/{row['id']}.jpg",
        display_url=f"/media/display/{row['id']}.jpg",
    )
