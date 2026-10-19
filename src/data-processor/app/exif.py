"""EXIF parsing with Pillow (JPEG, PNG, WebP, HEIF via pillow-heif)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from PIL import Image

# tag ids
MAKE, MODEL, ARTIST, COPYRIGHT, DATETIME = 0x010F, 0x0110, 0x013B, 0x8298, 0x0132
EXIF_IFD, GPS_IFD = 0x8769, 0x8825
DATETIME_ORIGINAL, OFFSET_TIME_ORIGINAL, OFFSET_TIME = 0x9003, 0x9011, 0x9010
EXPOSURE_TIME, F_NUMBER, ISO, FOCAL_LENGTH, LENS_MODEL = 0x829A, 0x829D, 0x8827, 0x920A, 0xA434
GPS_LAT_REF, GPS_LAT, GPS_LON_REF, GPS_LON = 1, 2, 3, 4


@dataclass
class ExifData:
    make: str | None = None
    model: str | None = None
    lens: str | None = None
    artist: str | None = None
    copyright: str | None = None
    taken_at: datetime | None = None       # timezone-aware when an offset is present, else naive
    has_offset: bool = False
    exposure_time: float | None = None
    f_number: float | None = None
    iso: int | None = None
    focal_length: float | None = None
    lat: float | None = None
    lon: float | None = None

    @property
    def has_camera(self) -> bool:
        return bool(self.make or self.model)


def _s(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, bytes):
        v = v.decode("utf-8", "ignore")
    v = str(v).strip().strip("\x00")
    return v or None


def _f(v) -> float | None:
    try:
        if v is None:
            return None
        if isinstance(v, tuple) and len(v) == 2:
            return float(v[0]) / float(v[1]) if v[1] else None
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _i(v) -> int | None:
    if isinstance(v, (tuple, list)) and v:
        v = v[0]
    f = _f(v)
    return int(round(f)) if f is not None else None


def _dms_to_deg(dms, ref) -> float | None:
    try:
        d, m, s = (_f(x) for x in dms)
        if d is None or m is None or s is None:
            return None
        deg = d + m / 60.0 + s / 3600.0
        ref = _s(ref) or ""
        return -deg if ref.upper() in ("S", "W") else deg
    except (TypeError, ValueError):
        return None


def _parse_dt(value, offset) -> tuple[datetime | None, bool]:
    text = _s(value)
    if not text:
        return None, False
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            break
        except ValueError:
            continue
    else:
        return None, False
    off = _s(offset)
    if off and len(off) >= 6 and off[0] in "+-":
        try:
            hours, minutes = int(off[1:3]), int(off[4:6])
            delta = timedelta(hours=hours, minutes=minutes)
            tz = timezone(delta if off[0] == "+" else -delta)
            return dt.replace(tzinfo=tz), True
        except ValueError:
            pass
    return dt, False


def read_exif(img: Image.Image) -> ExifData:
    """Read what we need from an opened image. Never raises on odd files."""
    out = ExifData()
    try:
        exif = img.getexif()
    except Exception:
        return out
    if not exif:
        return out
    out.make = _s(exif.get(MAKE))
    out.model = _s(exif.get(MODEL))
    out.artist = _s(exif.get(ARTIST))
    out.copyright = _s(exif.get(COPYRIGHT))

    try:
        ifd = exif.get_ifd(EXIF_IFD)
    except Exception:
        ifd = {}
    taken, has_off = _parse_dt(ifd.get(DATETIME_ORIGINAL), ifd.get(OFFSET_TIME_ORIGINAL) or ifd.get(OFFSET_TIME))
    if taken is None:
        taken, has_off = _parse_dt(exif.get(DATETIME), ifd.get(OFFSET_TIME))
    out.taken_at, out.has_offset = taken, has_off
    out.exposure_time = _f(ifd.get(EXPOSURE_TIME))
    out.f_number = _f(ifd.get(F_NUMBER))
    out.iso = _i(ifd.get(ISO))
    out.focal_length = _f(ifd.get(FOCAL_LENGTH))
    out.lens = _s(ifd.get(LENS_MODEL))

    try:
        gps = exif.get_ifd(GPS_IFD)
    except Exception:
        gps = {}
    if gps and GPS_LAT in gps and GPS_LON in gps:
        lat = _dms_to_deg(gps.get(GPS_LAT), gps.get(GPS_LAT_REF))
        lon = _dms_to_deg(gps.get(GPS_LON), gps.get(GPS_LON_REF))
        if lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0.0, 0.0):
            out.lat, out.lon = lat, lon
    return out
