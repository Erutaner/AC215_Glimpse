"""Turn a pool of Unsplash photos into one person's photo library:
pick trips, schedule them on a timeline, give every photo a timestamp,
a camera and GPS coordinates."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from . import config
from .unsplash import SourcePhoto

log = logging.getLogger("glimpse.collector.persona")


@dataclass
class Trip:
    id: str
    name: str
    kind: str                    # 'home' | 'city' | 'country'
    country: str
    city: str | None
    start: date
    end: date
    photos: list["PlannedPhoto"] = field(default_factory=list)


@dataclass
class PlannedPhoto:
    source: SourcePhoto
    trip: Trip
    taken_at: datetime           # timezone-aware local time
    tz_offset_hours: int
    camera_make: str
    camera_model: str
    lens: str | None
    iso: int
    f_number: float
    exposure_time: float
    focal_length: float
    lat: float | None
    lon: float | None
    gps_fabricated: bool
    place_city: str
    place_country: str


def tz_offset_for(lon: float) -> int:
    """Rough UTC offset from longitude (15 degrees per hour)."""
    return max(-12, min(14, int(round(lon / 15.0))))


def _tz(offset_hours: int) -> timezone:
    return timezone(timedelta(hours=offset_hours))


def _norm_country(name: str) -> str:
    return name.strip().lower()


def _country_matches(photo: SourcePhoto, spec: config.TripSpec) -> bool:
    names = {_norm_country(spec.country), *(_norm_country(a) for a in spec.aliases)}
    return _norm_country(photo.country) in names


def _daytime_hour(rng: random.Random, evening_bias: float = 0.15) -> tuple[int, int, int]:
    """Hour/minute/second with a daytime-heavy distribution."""
    r = rng.random()
    if r < evening_bias:
        h = rng.choice([19, 20, 21, 22])
    elif r < 0.55:
        h = rng.choice([9, 10, 11, 12, 13])
    else:
        h = rng.choice([14, 15, 16, 17, 18])
    return h, rng.randrange(60), rng.randrange(60)


def _phone_for(day: date) -> config.Phone:
    chosen = config.PHONES[0]
    for p in config.PHONES:
        if day >= p.since:
            chosen = p
    return chosen


def _phone_exposure(rng: random.Random, hour: int) -> tuple[int, float, float, float]:
    """(iso, f_number, exposure_time, focal_length) for a phone main camera."""
    if hour >= 19 or hour < 7:
        return rng.choice([250, 400, 640, 800]), 1.78, rng.choice([1 / 30, 1 / 25, 1 / 17]), 6.86
    return rng.choice([32, 40, 50, 64, 80, 100]), 1.78, rng.choice([1 / 120, 1 / 240, 1 / 500, 1 / 1000, 1 / 2000]), 6.86


def _camera_exposure(rng: random.Random, src: SourcePhoto) -> tuple[int, float, float, float]:
    iso = src.iso if src.iso and 25 <= src.iso <= 25600 else rng.choice([100, 200, 400])
    f = src.f_number if src.f_number and 0.9 <= src.f_number <= 32 else rng.choice([2.8, 4.0, 5.6, 8.0])
    exp = src.exposure_time if src.exposure_time and 1e-5 <= src.exposure_time <= 30 else rng.choice([1 / 250, 1 / 500, 1 / 125])
    fl = src.focal_length if src.focal_length and 4 <= src.focal_length <= 600 else rng.choice([24.0, 35.0, 50.0])
    return iso, f, exp, fl


class LibraryPlanner:
    def __init__(self, photos: list[SourcePhoto], target: int, seed: int):
        self.rng = random.Random(seed)
        self.pool = photos
        self.target = target
        self.used: set[str] = set()

    # ---- selection ---------------------------------------------------------

    def _candidates_for(self, spec: config.TripSpec) -> list[SourcePhoto]:
        if spec.city:
            cands = [p for p in self.pool if p.city == spec.city and _country_matches(p, spec)]
        else:
            cands = [p for p in self.pool if _country_matches(p, spec)]
        return [p for p in cands if p.id not in self.used]

    def plan_trips(self) -> list[Trip]:
        trips: list[Trip] = []
        specs = list(config.TRIPS)
        self.rng.shuffle(specs)
        n_trip_photos_target = int(self.target * (1 - config.HOME_SHARE))
        n_so_far = 0
        for i, spec in enumerate(specs):
            cands = self._candidates_for(spec)
            if len(cands) < spec.min_photos:
                log.info("skip trip %-28s only %d usable photos", spec.name, len(cands))
                continue
            n = min(len(cands), self.rng.randint(spec.min_photos, spec.max_photos))
            self.rng.shuffle(cands)
            chosen = cands[:n]
            self.used.update(p.id for p in chosen)
            trip = Trip(id=f"trip-{len(trips)+1:02d}", name=spec.name, kind="city" if spec.city else "country",
                        country=spec.country, city=spec.city, start=date.min, end=date.min)
            trip._spec = spec            # type: ignore[attr-defined]
            trip._chosen = chosen        # type: ignore[attr-defined]
            trips.append(trip)
            n_so_far += n
            if n_so_far >= n_trip_photos_target:
                break
        self._schedule(trips)
        return trips

    def _schedule(self, trips: list[Trip]) -> None:
        """Place trips on the timeline without overlaps, honouring month preferences."""
        windows: list[tuple[date, date]] = []
        years = list(range(config.TIMELINE_START.year, config.TIMELINE_END.year + 1))
        for trip in trips:
            spec: config.TripSpec = trip._spec  # type: ignore[attr-defined]
            n = len(trip._chosen)             # type: ignore[attr-defined]
            duration = max(2, min(10, 2 + n // 6 + self.rng.randint(0, 2)))
            placed = False
            for _attempt in range(200):
                y = self.rng.choice(years)
                m = self.rng.choice(spec.months)
                d = self.rng.randint(1, 26)
                try:
                    start = date(y, m, d)
                except ValueError:
                    continue
                end = start + timedelta(days=duration - 1)
                if start < config.TIMELINE_START or end > config.TIMELINE_END:
                    continue
                if any(not (end + timedelta(days=6) < ws or start - timedelta(days=6) > we) for ws, we in windows):
                    continue
                trip.start, trip.end = start, end
                windows.append((start, end))
                placed = True
                break
            if not placed:   # fall back: first free slot anywhere
                cursor = config.TIMELINE_START
                for ws, we in sorted(windows):
                    if cursor + timedelta(days=duration + 12) < ws:
                        break
                    cursor = max(cursor, we + timedelta(days=7))
                trip.start, trip.end = cursor, cursor + timedelta(days=duration - 1)
                windows.append((trip.start, trip.end))
        trips.sort(key=lambda t: t.start)
        for i, t in enumerate(trips, 1):
            t.id = f"trip-{i:02d}"

    # ---- per-photo attributes --------------------------------------------

    def _assign(self, src: SourcePhoto, trip: Trip, day: date, lat: float | None, lon: float | None,
                gps_fabricated: bool, city: str, country: str, evening_bias: float) -> PlannedPhoto:
        h, mi, s = _daytime_hour(self.rng, evening_bias)
        ref_lon = lon if lon is not None else src.lon
        off = tz_offset_for(ref_lon)
        taken = datetime(day.year, day.month, day.day, h, mi, s, tzinfo=_tz(off))
        if self.rng.random() < config.PHONE_SHARE or not src.camera_model:
            phone = _phone_for(day)
            iso, f, exp, fl = _phone_exposure(self.rng, h)
            make, model, lens = phone.make, phone.model, phone.lens
        else:
            iso, f, exp, fl = _camera_exposure(self.rng, src)
            make, model, lens = src.camera_make or "Unknown", src.camera_model, None
        return PlannedPhoto(
            source=src, trip=trip, taken_at=taken, tz_offset_hours=off,
            camera_make=make, camera_model=model, lens=lens,
            iso=iso, f_number=f, exposure_time=exp, focal_length=fl,
            lat=lat, lon=lon, gps_fabricated=gps_fabricated,
            place_city=city, place_country=country,
        )

    def fill_trips(self, trips: list[Trip]) -> None:
        for trip in trips:
            chosen: list[SourcePhoto] = trip._chosen  # type: ignore[attr-defined]
            days = [trip.start + timedelta(days=i) for i in range((trip.end - trip.start).days + 1)]
            # busier middle days
            weights = [1.0 if i in (0, len(days) - 1) else 2.0 for i in range(len(days))]
            for src in chosen:
                day = self.rng.choices(days, weights=weights)[0]
                no_gps = self.rng.random() < config.TRIP_NO_GPS_SHARE
                lat = None if no_gps else src.lat + self.rng.uniform(-0.003, 0.003)
                lon = None if no_gps else src.lon + self.rng.uniform(-0.003, 0.003)
                trip.photos.append(self._assign(src, trip, day, lat, lon, False, src.city or trip.city or "", src.country, 0.2))
            trip.photos.sort(key=lambda p: p.taken_at)

    def plan_home(self, trips: list[Trip], n_home: int) -> Trip:
        """Everyday photos at home, spread over the timeline outside trips."""
        home_rows = [p for p in self.pool if p.city == config.HOME_CITY and p.id not in self.used]
        everyday = [p for p in self.pool if p.id not in self.used and p.city != config.HOME_CITY
                    and len(set(p.keywords) & config.EVERYDAY_KEYWORDS) >= 2]
        self.rng.shuffle(home_rows)
        self.rng.shuffle(everyday)
        chosen = home_rows[:n_home]
        if len(chosen) < n_home:
            chosen += everyday[: n_home - len(chosen)]
        self.used.update(p.id for p in chosen)

        home = Trip(id="home", name=f"Home · {config.HOME_CITY}", kind="home", country=config.HOME_COUNTRY,
                    city=config.HOME_CITY, start=config.TIMELINE_START, end=config.TIMELINE_END)
        if home_rows:
            clat = sum(p.lat for p in home_rows) / len(home_rows)
            clon = sum(p.lon for p in home_rows) / len(home_rows)
        else:
            clat, clon = 37.7749, -122.4194
        busy = [(t.start, t.end) for t in trips]
        all_days = [config.TIMELINE_START + timedelta(days=i)
                    for i in range((config.TIMELINE_END - config.TIMELINE_START).days + 1)]
        free_days = [d for d in all_days if not any(s <= d <= e for s, e in busy)]
        weights = [2.0 if d.weekday() >= 5 else 1.0 for d in free_days]
        for src in chosen:
            day = self.rng.choices(free_days, weights=weights)[0]
            no_gps = self.rng.random() < config.HOME_NO_GPS_SHARE
            lat = None if no_gps else clat + self.rng.uniform(-0.02, 0.02)
            lon = None if no_gps else clon + self.rng.uniform(-0.02, 0.02)
            fabricated = src.city != config.HOME_CITY
            home.photos.append(self._assign(src, home, day, lat, lon, fabricated, config.HOME_CITY, config.HOME_COUNTRY, 0.3))
        home.photos.sort(key=lambda p: p.taken_at)
        return home
