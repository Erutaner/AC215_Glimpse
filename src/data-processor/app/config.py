from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
LIBRARY_DIR = DATA_DIR / "raw" / "library"
DERIVED_DIR = DATA_DIR / "derived"
THUMB_DIR = DERIVED_DIR / "thumbs"
DISPLAY_DIR = DERIVED_DIR / "display"
DVC_FILE = DATA_DIR / "raw" / "library.dvc"

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://glimpse:glimpse@localhost:5432/glimpse")
CHROMA_HOST = os.environ.get("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8001"))
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "photos")
EMBED_SERVICE_URL = os.environ.get("EMBED_SERVICE_URL", "http://localhost:8100").rstrip("/")

WATCH_INTERVAL_SECONDS = float(os.environ.get("WATCH_INTERVAL_SECONDS", "5"))
INITIAL_DONE_MARKER = Path(os.environ.get("INITIAL_DONE_MARKER", "/tmp/initial_batch_done"))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}
EMBED_BATCH = 32
THUMB_SIDE = 480
DISPLAY_SIDE = 1600

# duplicate grouping thresholds
DUP_PHASH_STRICT = 6          # hamming distance on 64-bit pHash: near-identical
DUP_PHASH_LOOSE = 12
DUP_COS_STRICT = 0.96
DUP_COS_LOOSE = 0.90
DUP_TIME_WINDOW_S = 180       # a burst / retake happens within this window

# event clustering
EVENT_GAP_HOURS = 36
EVENT_GAP_HOURS_IF_MOVED = 6
EVENT_MOVE_KM = 50
EVENT_MIN_PHOTOS_FOR_COLLECTION = 5
