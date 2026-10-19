"""Image I/O for the collector: download, resize, write real EXIF, create
near-duplicate variants, render synthetic screenshots."""

from __future__ import annotations

import io
import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import piexif
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from . import config
from .persona import PlannedPhoto

log = logging.getLogger("glimpse.collector.imaging")

UA = "GlimpseCollector/0.1 (AC215 course project; research use of the Unsplash Lite dataset)"


# ---- download ----------------------------------------------------------------

def download(image_url: str, max_side: int = config.MAX_SIDE, retries: int = 3) -> Image.Image:
    url = f"{image_url}?w={max_side}&q=85&fm=jpg&fit=max"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": UA})
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content))
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_side, max_side))
            return img
        except Exception as e:  # network hiccup, truncated file...
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed for {image_url}: {last}")


# ---- EXIF ----------------------------------------------------------------------

def _rational(x: float, limit: int = 10000) -> tuple[int, int]:
    fr = Fraction(x).limit_denominator(limit)
    return fr.numerator, fr.denominator


def _dms(deg: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    deg = abs(deg)
    d = int(deg)
    m_full = (deg - d) * 60
    m = int(m_full)
    s = round((m_full - m) * 60 * 10000)
    return (d, 1), (m, 1), (s, 10000)


def _exif_dt(dt: datetime) -> str:
    return dt.strftime("%Y:%m:%d %H:%M:%S")


def _exif_offset(hours: int) -> str:
    sign = "+" if hours >= 0 else "-"
    return f"{sign}{abs(hours):02d}:00"


def build_exif(p: PlannedPhoto, taken_at: datetime, width: int, height: int, software: str | None = None) -> bytes:
    """Real EXIF (0th/Exif/GPS IFDs) as phones and cameras write it."""
    src = p.source
    zeroth = {
        piexif.ImageIFD.Make: p.camera_make.encode(),
        piexif.ImageIFD.Model: p.camera_model.encode(),
        piexif.ImageIFD.DateTime: _exif_dt(taken_at).encode(),
        piexif.ImageIFD.Artist: f"{src.photographer} (Unsplash)".encode("utf-8", "ignore"),
        piexif.ImageIFD.Copyright: f"Photo by {src.photographer} on Unsplash, {src.url}".encode("utf-8", "ignore"),
        piexif.ImageIFD.Orientation: 1,
        piexif.ImageIFD.XResolution: (72, 1),
        piexif.ImageIFD.YResolution: (72, 1),
        piexif.ImageIFD.ResolutionUnit: 2,
    }
    if software:
        zeroth[piexif.ImageIFD.Software] = software.encode()
    exif = {
        piexif.ExifIFD.DateTimeOriginal: _exif_dt(taken_at).encode(),
        piexif.ExifIFD.DateTimeDigitized: _exif_dt(taken_at).encode(),
        piexif.ExifIFD.OffsetTimeOriginal: _exif_offset(p.tz_offset_hours).encode(),
        piexif.ExifIFD.OffsetTime: _exif_offset(p.tz_offset_hours).encode(),
        piexif.ExifIFD.ExposureTime: _rational(p.exposure_time),
        piexif.ExifIFD.FNumber: _rational(p.f_number, 100),
        piexif.ExifIFD.ISOSpeedRatings: int(p.iso),
        piexif.ExifIFD.FocalLength: _rational(p.focal_length, 100),
        piexif.ExifIFD.PixelXDimension: width,
        piexif.ExifIFD.PixelYDimension: height,
        piexif.ExifIFD.ColorSpace: 1,
    }
    if p.lens:
        exif[piexif.ExifIFD.LensModel] = p.lens.encode()
    gps = {}
    if p.lat is not None and p.lon is not None:
        gps = {
            piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0),
            piexif.GPSIFD.GPSLatitudeRef: b"N" if p.lat >= 0 else b"S",
            piexif.GPSIFD.GPSLatitude: _dms(p.lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if p.lon >= 0 else b"W",
            piexif.GPSIFD.GPSLongitude: _dms(p.lon),
        }
    return piexif.dump({"0th": zeroth, "Exif": exif, "GPS": gps, "1st": {}, "thumbnail": None})


def save_jpeg(img: Image.Image, path: Path, exif_bytes: bytes, quality: int = config.JPEG_QUALITY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=quality, exif=exif_bytes, subsampling=1, optimize=True)


# ---- near-duplicate variants ------------------------------------------------------

@dataclass
class Variant:
    kind: str
    seconds_after: int
    image: Image.Image


def make_variant(base: Image.Image, kind: str, rng: random.Random) -> Variant:
    w, h = base.size
    if kind == "burst":            # near-identical frame from the same burst
        dx, dy = int(w * rng.uniform(0.005, 0.03)), int(h * rng.uniform(0.005, 0.03))
        img = base.crop((dx, dy, w - rng.randint(0, dx or 1), h - rng.randint(0, dy or 1))).resize((w, h), Image.LANCZOS)
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.95, 1.05))
        return Variant(kind, rng.randint(1, 4), img)
    if kind == "blur":             # camera shake
        img = base.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.5, 4.5)))
        return Variant(kind, rng.randint(2, 12), img)
    if kind == "dark":             # under-exposed frame
        img = ImageEnhance.Brightness(base).enhance(rng.uniform(0.33, 0.5))
        return Variant(kind, rng.randint(2, 12), img)
    if kind == "recrop":           # zoomed-in retake
        f = rng.uniform(0.10, 0.18)
        img = base.crop((int(w * f), int(h * f), int(w * (1 - f)), int(h * (1 - f)))).resize((w, h), Image.LANCZOS)
        return Variant(kind, rng.randint(5, 45), img)
    raise ValueError(kind)


# ---- synthetic screenshots ------------------------------------------------------

def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_screenshot(kind: str, rng: random.Random, when: datetime) -> Image.Image:
    """A phone screenshot: status bar + an app-like layout. No EXIF, flat colours,
    lots of text: everything a photo is not."""
    dark = rng.random() < 0.4
    W, H = (1170, 2532) if rng.random() < 0.7 else (1080, 2400)
    bg = (18, 18, 20) if dark else (255, 255, 255)
    fg = (240, 240, 240) if dark else (20, 20, 24)
    muted = (140, 140, 148) if dark else (120, 120, 128)
    card = (34, 34, 38) if dark else (242, 242, 247)
    accent = rng.choice([(10, 132, 255), (52, 199, 89), (255, 149, 0), (175, 82, 222)])
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    big, mid, small = _font(64), _font(40), _font(32)

    # status bar
    d.text((60, 44), f"{when.hour % 12 or 12}:{when.minute:02d}", font=mid, fill=fg)
    d.rounded_rectangle((W - 150, 50, W - 60, 92), 10, outline=fg, width=4)
    d.rectangle((W - 146, 56, W - 146 + int(80 * rng.uniform(0.3, 1.0)), 86), fill=fg)

    y = 180
    if kind == "chat":
        d.text((60, y), rng.choice(["Mom", "Alex", "Trip planning 🧳", "Roommates"]), font=big, fill=fg)
        y += 140
        for i in range(rng.randint(7, 11)):
            mine = rng.random() < 0.5
            tw = rng.randint(300, W - 300)
            th = rng.choice([90, 130, 170])
            x0 = W - 60 - tw if mine else 60
            d.rounded_rectangle((x0, y, x0 + tw, y + th), 36, fill=accent if mine else card)
            for k in range(th // 50):
                d.line((x0 + 36, y + 40 + k * 44, x0 + tw - 36 - rng.randint(0, tw // 3), y + 40 + k * 44),
                       fill=(255, 255, 255) if mine else muted, width=14)
            y += th + 28
    elif kind == "settings":
        d.text((60, y), rng.choice(["Settings", "Wi-Fi", "Battery", "Privacy & Security"]), font=big, fill=fg)
        y += 160
        for _ in range(rng.randint(3, 5)):
            n = rng.randint(2, 5)
            d.rounded_rectangle((60, y, W - 60, y + n * 110), 30, fill=card)
            for k in range(n):
                yy = y + k * 110
                d.rounded_rectangle((100, yy + 25, 160, yy + 85), 14, fill=rng.choice([accent, (255, 59, 48), (88, 86, 214)]))
                d.line((200, yy + 55, 200 + rng.randint(200, 500), yy + 55), fill=fg, width=12)
                d.text((W - 150, yy + 32), "›", font=mid, fill=muted)
                if k < n - 1:
                    d.line((200, yy + 110, W - 60, yy + 110), fill=bg, width=2)
            y += n * 110 + 60
    elif kind == "map":
        d.rectangle((0, 0, W, H), fill=(226, 232, 220) if not dark else (28, 32, 30))
        for _ in range(60):   # blocks
            x0, y0 = rng.randint(0, W), rng.randint(200, H - 300)
            d.rectangle((x0, y0, x0 + rng.randint(40, 180), y0 + rng.randint(40, 160)), fill=(212, 216, 205) if not dark else (40, 44, 42))
        for _ in range(14):   # roads
            x0, y0 = rng.randint(0, W), rng.randint(200, H - 300)
            if rng.random() < 0.5:
                d.line((0, y0, W, y0 + rng.randint(-200, 200)), fill=(255, 255, 255) if not dark else (70, 72, 70), width=rng.randint(10, 28))
            else:
                d.line((x0, 0, x0 + rng.randint(-200, 200), H), fill=(255, 255, 255) if not dark else (70, 72, 70), width=rng.randint(10, 28))
        pts = [(rng.randint(100, W - 100), rng.randint(400, H - 500)) for _ in range(6)]
        d.line(pts, fill=(10, 132, 255), width=22, joint="curve")
        d.ellipse((pts[-1][0] - 30, pts[-1][1] - 30, pts[-1][0] + 30, pts[-1][1] + 30), fill=(255, 59, 48), outline="white", width=8)
        d.rounded_rectangle((40, H - 420, W - 40, H - 60), 40, fill=bg)
        d.text((90, H - 370), rng.choice(["12 min", "25 min", "1 hr 5 min"]), font=big, fill=fg)
        d.text((90, H - 280), rng.choice(["Fastest route · 4.2 mi", "via I-80 · 18 mi", "Walk · 0.6 mi"]), font=small, fill=muted)
        d.rounded_rectangle((90, H - 200, W - 90, H - 100), 30, fill=accent)
    elif kind == "notes":
        d.text((60, y), rng.choice(["Packing list", "Groceries", "Ideas", "Call notes"]), font=big, fill=fg)
        y += 150
        for _ in range(rng.randint(10, 16)):
            d.rounded_rectangle((60, y + 6, 100, y + 46), 8, outline=muted, width=4)
            d.line((130, y + 26, 130 + rng.randint(150, W - 300), y + 26), fill=fg, width=12)
            y += 84
    else:  # weather
        d.text((60, y), rng.choice(["San Francisco", "Reykjavík", "Tokyo", "Lisbon"]), font=big, fill=fg)
        d.text((60, y + 110), f"{rng.randint(-5, 33)}°", font=_font(220), fill=fg)
        d.text((60, y + 380), rng.choice(["Partly cloudy", "Light rain", "Clear", "Fog"]), font=mid, fill=muted)
        y += 520
        for _ in range(7):
            d.rounded_rectangle((60, y, W - 60, y + 110), 24, fill=card)
            d.line((100, y + 55, 260, y + 55), fill=fg, width=12)
            d.ellipse((W // 2 - 30, y + 25, W // 2 + 30, y + 85), fill=rng.choice([(255, 204, 0), muted, accent]))
            d.line((W - 320, y + 55, W - 120, y + 55), fill=fg, width=12)
            y += 130
    return img
