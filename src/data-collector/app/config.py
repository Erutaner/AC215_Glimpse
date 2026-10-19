"""Collector configuration: paths, the synthetic owner ("persona") of the
library, and the trips the library is built from.

The photos are real (Unsplash Lite research dataset); the *ownership story*
is fabricated: one person, one home city, a few dozen trips between 2023 and
2026, two phones and a camera. That story is written into the files as real
EXIF so the rest of the pipeline cannot cheat: downstream containers only ever
see pixels and EXIF, never this file or the manifest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
CACHE_DIR = DATA_DIR / "cache"
UNSPLASH_DIR = CACHE_DIR / "unsplash-lite"
LIBRARY_DIR = DATA_DIR / "raw" / "library"
EVAL_DIR = DATA_DIR / "eval"
DONE_MARKER = LIBRARY_DIR / ".collector-done.json"

UNSPLASH_ZIP_URL = "https://unsplash.com/data/lite/latest"
UNSPLASH_TSV_MEMBERS = ("photos.tsv000", "keywords.tsv000", "TERMS.md", "README.md", "DOCS.md")

TARGET_PHOTOS = int(os.environ.get("LIBRARY_TARGET_PHOTOS", "820"))
SEED = int(os.environ.get("DATA_SEED", "215"))
MAX_SIDE = 1280           # downloaded/stored image size
JPEG_QUALITY = 88
DOWNLOAD_WORKERS = 8

TIMELINE_START = date(2023, 2, 1)
TIMELINE_END = date(2026, 9, 30)

GCS_BUCKET = os.environ.get("GCS_BUCKET", "")
GCS_PREFIX = "library/raw"


@dataclass(frozen=True)
class Phone:
    make: str
    model: str
    lens: str
    since: date


# The persona switched phones once.
PHONES = [
    Phone("Apple", "iPhone 13 Pro", "iPhone 13 Pro back triple camera 5.7mm f/1.5", date(2000, 1, 1)),
    Phone("Apple", "iPhone 16 Pro", "iPhone 16 Pro back triple camera 6.765mm f/1.78", date(2024, 9, 20)),
]
PHONE_SHARE = 0.65        # share of photos taken with the phone (rest keep the Unsplash camera)

HOME_CITY = "San Francisco"
HOME_COUNTRY = "United States"
HOME_SHARE = 0.25         # share of the library that is "everyday" photos at home
HOME_NO_GPS_SHARE = 0.12  # some home photos have no GPS (location services off)
TRIP_NO_GPS_SHARE = 0.03

# Keywords that make a photo plausible as an "everyday at home" shot.
EVERYDAY_KEYWORDS = {
    "food", "coffee", "breakfast", "dinner", "lunch", "dessert", "cake", "pizza", "bread", "fruit",
    "vegetable", "meal", "dish", "cup", "tea", "drink", "dog", "cat", "pet", "puppy", "kitten",
    "plant", "flower", "houseplant", "desk", "laptop", "home", "kitchen", "room", "interior",
    "street", "bike", "bicycle", "friends", "party", "portrait", "person", "book", "window",
    "park", "garden", "market", "shop", "cafe", "restaurant", "bar", "car", "night", "city",
}


@dataclass(frozen=True)
class TripSpec:
    name: str
    country: str
    city: str | None = None            # None -> road trip across the country
    months: tuple[int, ...] = tuple(range(1, 13))
    min_photos: int = 14
    max_photos: int = 40
    aliases: tuple[str, ...] = field(default_factory=tuple)   # other spellings of the country in the dataset


# Candidate trips. The scheduler drops a trip if the dataset cannot supply
# min_photos usable photos for it.
TRIPS: list[TripSpec] = [
    TripSpec("Yosemite", "United States", "Yosemite Valley", months=(5, 6, 7, 8, 9)),
    TripSpec("New York", "United States", "New York"),
    TripSpec("London", "United Kingdom", "London"),
    TripSpec("Los Angeles", "United States", "Los Angeles"),
    TripSpec("Ski week in Silverthorne", "United States", "Silverthorne", months=(1, 2, 3, 12)),
    TripSpec("Toronto", "Canada", "Toronto", months=(5, 6, 7, 8, 9, 10)),
    TripSpec("Paris", "France", "Paris"),
    TripSpec("Chicago", "United States", "Chicago", months=(5, 6, 7, 8, 9, 10)),
    TripSpec("Cairns and the reef", "Australia", "Cairns City", months=(6, 7, 8, 9)),
    TripSpec("Melbourne", "Australia", "Melbourne", months=(11, 12, 1, 2, 3)),
    TripSpec("Banff", "Canada", "Banff", months=(6, 7, 8, 9)),
    TripSpec("Berlin", "Germany", "Berlin", aliases=("Deutschland",)),
    TripSpec("Vancouver", "Canada", "Vancouver", months=(5, 6, 7, 8, 9)),
    TripSpec("Singapore", "Singapore", "Singapore"),
    TripSpec("Cape Town", "South Africa", "Cape Town", months=(1, 2, 3, 10, 11, 12)),
    TripSpec("Moab", "United States", "Moab", months=(4, 5, 9, 10)),
    TripSpec("Iceland road trip", "Iceland", None, months=(6, 7, 8), min_photos=24, max_photos=48),
    TripSpec("Switzerland", "Switzerland", None, months=(6, 7, 8, 9), aliases=("Schweiz", "Suisse"), max_photos=40),
    TripSpec("Italy", "Italy", None, months=(4, 5, 6, 9, 10), aliases=("Italia",), max_photos=44),
    TripSpec("New Zealand", "New Zealand", None, months=(1, 2, 3, 11, 12), max_photos=40),
    TripSpec("Portugal", "Portugal", None, months=(4, 5, 6, 9, 10)),
    TripSpec("Norway", "Norway", None, months=(6, 7, 8), aliases=("Norge",)),
    TripSpec("Japan", "Japan", None, months=(3, 4, 11), aliases=("日本",)),
    TripSpec("Greek islands", "Greece", None, months=(5, 6, 9, 10), aliases=("Ελλάδα",)),
    TripSpec("Bali", "Indonesia", None, months=(5, 6, 7, 8, 9)),
    TripSpec("Maldives", "Maldives", None, months=(1, 2, 3, 11, 12), max_photos=30),
]

# Near-duplicate variants: realistic failure modes of a phone burst.
VARIANT_BASES = 70
VARIANT_KINDS = ("burst", "blur", "dark", "recrop")
VARIANT_DELAY_SECONDS = {"burst": (1, 4), "blur": (2, 12), "dark": (2, 12), "recrop": (5, 45)}
EXACT_COPIES = 10
SCREENSHOTS = 14
