"""Offline reverse geocoding (reverse_geocoder, GeoNames cities1000). No GPS
coordinate ever leaves the processor: the database keeps lat/lon for
filtering, the API only exposes the place label."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

log = logging.getLogger("glimpse.processor.geocode")

COUNTRY_NAMES = {
    "US": "United States", "CA": "Canada", "GB": "United Kingdom", "FR": "France", "DE": "Germany", "IT": "Italy",
    "ES": "Spain", "PT": "Portugal", "NL": "Netherlands", "BE": "Belgium", "CH": "Switzerland", "AT": "Austria",
    "IS": "Iceland", "NO": "Norway", "SE": "Sweden", "DK": "Denmark", "FI": "Finland", "IE": "Ireland",
    "GR": "Greece", "TR": "Türkiye", "PL": "Poland", "CZ": "Czechia", "HU": "Hungary", "RO": "Romania",
    "HR": "Croatia", "SI": "Slovenia", "RU": "Russia", "UA": "Ukraine", "JP": "Japan", "KR": "South Korea",
    "CN": "China", "TW": "Taiwan", "HK": "Hong Kong", "SG": "Singapore", "MY": "Malaysia", "TH": "Thailand",
    "VN": "Vietnam", "ID": "Indonesia", "PH": "Philippines", "IN": "India", "NP": "Nepal", "LK": "Sri Lanka",
    "AE": "United Arab Emirates", "IL": "Israel", "JO": "Jordan", "EG": "Egypt", "MA": "Morocco", "ZA": "South Africa",
    "KE": "Kenya", "TZ": "Tanzania", "AU": "Australia", "NZ": "New Zealand", "MX": "Mexico", "BR": "Brazil",
    "AR": "Argentina", "CL": "Chile", "PE": "Peru", "CO": "Colombia", "CR": "Costa Rica", "CU": "Cuba",
    "MV": "Maldives", "IR": "Iran", "GE": "Georgia", "AM": "Armenia", "MT": "Malta", "CY": "Cyprus",
}


@dataclass
class Place:
    city: str | None
    region: str | None
    country: str | None
    label: str | None


@lru_cache(maxsize=4096)
def reverse(lat: float, lon: float) -> Place:
    try:
        import reverse_geocoder as rg

        hit = rg.search((round(lat, 4), round(lon, 4)), mode=1)[0]
    except Exception as e:  # pragma: no cover - network/index problems
        log.warning("reverse geocoding failed: %s", e)
        return Place(None, None, None, None)
    city = hit.get("name") or None
    region = hit.get("admin1") or None
    cc = hit.get("cc") or ""
    country = COUNTRY_NAMES.get(cc, cc or None)
    if city and cc == "US" and region:
        label = f"{city}, {region}"
    elif city and country:
        label = f"{city}, {country}"
    else:
        label = country
    return Place(city, region, country, label)
