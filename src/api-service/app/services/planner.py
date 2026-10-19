"""Turn natural language into a query plan: CLIP prompts + metadata filters +
intent. Plain visual queries ("a dog on the beach") skip the language model;
anything with time, place, camera or counting words goes through it."""

from __future__ import annotations

import logging
import re
import time
from datetime import date

from .. import schemas
from ..llm.base import LLMUnavailable, json_schema_object
from .context import AppContext

log = logging.getLogger("glimpse.api.planner")

TIME_WORDS = r"\b(20\d\d|last|ago|yesterday|today|this|week|month|year|winter|spring|summer|autumn|fall|christmas|holiday|" \
             r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(tember)?|oct(ober)?|nov(ember)?|dec(ember)?|" \
             r"morning|evening|night|weekend|trip|vacation|first|latest|recent|oldest|newest|before|after|during|between|since)\b"
COUNT_WORDS = r"\b(how many|count|number of|total|most|least|which (city|country|month|year)|stats?|breakdown|per (year|month|country|city))\b"
CAMERA_WORDS = r"\b(iphone|canon|nikon|sony|fuji|fujifilm|dslr|camera|gopro|drone|pixel|samsung)\b"

PLAN_SCHEMA = json_schema_object(
    {
        "intent": {"type": "string", "enum": ["search", "count", "list", "stats"]},
        "prompts": {"type": "array", "items": {"type": "string"}},
        "concept": {"type": "string"},
        "filters": json_schema_object(
            {
                "date_from": {"type": "string"},
                "date_to": {"type": "string"},
                "country": {"type": "string"},
                "city": {"type": "string"},
                "place": {"type": "string"},
                "camera": {"type": "string"},
                "include_screenshots": {"type": "boolean"},
                "screenshots_only": {"type": "boolean"},
            }
        ),
        "group_by": {"type": "string", "enum": ["year", "month", "month_of_year", "country", "city", "camera", "weekday", "hour", "tag"]},
        "rationale": {"type": "string"},
    },
    required=["intent", "prompts", "filters"],
)

SYSTEM = """You turn a request about someone's personal photo library into a structured plan.
The library is searched with CLIP: `prompts` must be short, concrete, visual descriptions of what the
photo looks like (e.g. "a foggy hiking trail in the mountains"), never abstract words, dates or place names.
Anything about WHEN or WHERE a photo was taken, or which camera, goes into `filters`, not into prompts.

Rules:
- intent: "search" to find photos; "count" when they ask how many (set `concept` to a visual description of
  what to count, e.g. "a dog"; leave it empty for a pure metadata count); "stats" for breakdowns
  (set `group_by`); "list" to show photos purely by metadata (no visual content).
- Dates: resolve relative expressions using today's date. Use ISO dates: date_from inclusive, date_to exclusive.
  "last winter" = Dec 1 of the previous year to Mar 1 of this year (adjust if we are before March).
  A bare year means the whole year. A month name without a year means the most recent occurrence.
- Places: map to the library's known places when the request matches one (list below). Use `country` for a
  country, `city` for a city, `place` for a region or free-text place word when unsure.
- Cameras: map to the known camera list when possible, else leave empty.
- prompts: 1-3 variants. If the request has no visual content (e.g. "photos from Japan"), return an empty list.
- Never invent filters that are not implied by the request.
"""


def needs_planner(text: str) -> bool:
    t = text.lower()
    return bool(re.search(TIME_WORDS, t) or re.search(COUNT_WORDS, t) or re.search(CAMERA_WORDS, t) or re.search(r"\bin\s+[A-Z]", text) or re.search(r"\b(from|at|near)\s+[A-Z]", text))


_PLACES_CACHE: dict[str, tuple[float, tuple[list[str], list[str], list[str]]]] = {}
_PLACES_TTL_S = 300.0


def _known_places(ctx: AppContext) -> tuple[list[str], list[str], list[str]]:
    """Countries, cities and cameras present in the library; refreshed every few minutes."""
    now = time.time()
    cached = _PLACES_CACHE.get("places")
    if cached and now - cached[0] < _PLACES_TTL_S:
        return cached[1]
    countries = [r["country"] for r in ctx.db.fetch_all("SELECT country, count(*) c FROM photos WHERE country IS NOT NULL GROUP BY country ORDER BY c DESC LIMIT 60")]
    cities = [r["city"] for r in ctx.db.fetch_all("SELECT city, count(*) c FROM photos WHERE city IS NOT NULL GROUP BY city ORDER BY c DESC LIMIT 120")]
    cameras = [r["m"] for r in ctx.db.fetch_all("SELECT coalesce(camera_model, camera_make) m, count(*) c FROM photos WHERE camera_model IS NOT NULL GROUP BY 1 ORDER BY c DESC LIMIT 30")]
    _PLACES_CACHE["places"] = (now, (countries, cities, cameras))
    return countries, cities, cameras


def library_context(ctx: AppContext) -> str:
    countries, cities, cameras = _known_places(ctx)
    span = ctx.db.fetch_one("SELECT min(taken_at) a, max(taken_at) b FROM photos WHERE deleted_at IS NULL")
    return (
        f"Today is {date.today().isoformat()}.\n"
        f"Library spans {span['a'].date() if span and span['a'] else '?'} to {span['b'].date() if span and span['b'] else '?'}.\n"
        f"Known countries: {', '.join(countries)}.\nKnown cities: {', '.join(cities)}.\nKnown cameras: {', '.join(cameras)}."
    )


def _merge_filters(base: schemas.Filters, planned: dict) -> schemas.Filters:
    data = base.model_dump()
    for k, v in (planned or {}).items():
        if v in (None, "", False) or k not in data:
            continue
        data[k] = v
    return schemas.Filters(**data)


def plan(ctx: AppContext, text: str, base: schemas.Filters | None = None, force: bool = False) -> schemas.QueryPlan:
    base = base or schemas.Filters()
    if not force and not needs_planner(text):
        return schemas.QueryPlan(intent="search", prompts=[text], filters=base, used_llm=False)
    try:
        raw = ctx.llm.structured(SYSTEM + "\n" + library_context(ctx), text, PLAN_SCHEMA)
    except LLMUnavailable:
        return schemas.QueryPlan(intent="search", prompts=[text], filters=base, used_llm=False, rationale="no language model configured")
    except Exception as e:
        log.warning("planner failed (%s: %s); falling back to plain search", type(e).__name__, e)
        return schemas.QueryPlan(intent="search", prompts=[text], filters=base, used_llm=False, rationale=f"planner error: {type(e).__name__}")
    prompts = [p.strip() for p in raw.get("prompts") or [] if p and p.strip()]
    return schemas.QueryPlan(
        intent=raw.get("intent") or "search",
        prompts=prompts,
        concept=(raw.get("concept") or "").strip() or None,
        filters=_merge_filters(base, raw.get("filters") or {}),
        group_by=(raw.get("group_by") or "").strip() or None,
        rationale=raw.get("rationale"),
        used_llm=True,
    )


def plan_search(ctx: AppContext, text: str, base: schemas.Filters) -> schemas.QueryPlan:
    p = plan(ctx, text, base)
    if not p.prompts and p.intent in ("search", "list"):
        p.prompts = [] if p.intent == "list" else [text]
    return p
