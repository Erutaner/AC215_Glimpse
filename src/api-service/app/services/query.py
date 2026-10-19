"""Complex multimodal queries: "How many dog photos did I take in Peru in 2025?"
Plan with the language model, execute deterministically, qualify uncertainty."""

from __future__ import annotations

import time

from .. import db as dbmod, schemas, serializers
from . import planner, search as searchmod, stats as statsmod, tools
from .context import AppContext


def _describe_filters(f: schemas.Filters) -> str:
    bits = []
    if f.date_from or f.date_to:
        bits.append(f"between {f.date_from or 'the beginning'} and {f.date_to or 'now'}")
    for key in ("city", "country", "place"):
        v = getattr(f, key)
        if v:
            bits.append(f"in {v}")
            break
    if f.camera:
        bits.append(f"taken with {f.camera}")
    return " ".join(bits)


def run(ctx: AppContext, req: schemas.QueryRequest) -> schemas.QueryResponse:
    t0 = time.perf_counter()
    plan = planner.plan(ctx, req.question, force=True)
    flt = searchmod.filters_to_photo_filter(plan.filters)
    where = _describe_filters(plan.filters)
    photos: list[schemas.SearchHit] = []
    count = confident = uncertain = None
    stats_rows = None

    if plan.intent == "count":
        if plan.concept:
            data = tools.concept_count(ctx, plan.concept, flt)
            count, confident, uncertain = data["count"], data["confident"], data["uncertain"]
            rows = dbmod.photos_by_ids(ctx.db, data["sample_ids"])
            photos = [schemas.SearchHit(photo=serializers.photo(rows[i]), score=0.0, matched_tags=[]) for i in data["sample_ids"] if i in rows]
            if count == 0:
                answer = f"I don't see any photos of {plan.concept} {where}.".replace("  ", " ")
            elif uncertain:
                answer = f"About {count} photos of {plan.concept} {where}: {confident} confident matches and {uncertain} that might be."
            else:
                answer = f"{count} photos of {plan.concept} {where}."
        else:
            count = statsmod.count(ctx, flt)
            confident, uncertain = count, 0
            answer = f"{count} photos {where}.".replace("  ", " ")
    elif plan.intent == "stats":
        res = statsmod.stats(ctx, plan.group_by or "year", flt)
        stats_rows = [r.model_dump() for r in res.rows]
        top = ", ".join(f"{r.label}: {r.count}" for r in res.rows[:6])
        answer = f"{res.total} photos {where} broken down by {res.by}: {top}."
    else:
        if plan.prompts:
            vec = searchmod.query_vector(ctx, plan.prompts)
            photos, _ = searchmod.vector_search(ctx, vec, req.k, flt)
            answer = f"Here are the photos that look like {plan.prompts[0]} {where}.".replace("  ", " ")
        else:
            rows, total = dbmod.list_photos(ctx.db, flt, sort="newest", page=1, page_size=req.k)
            photos = [schemas.SearchHit(photo=serializers.photo(r), score=0.0, matched_tags=[]) for r in rows]
            count = total
            answer = f"{total} photos {where}, newest first.".replace("  ", " ")

    return schemas.QueryResponse(
        question=req.question, plan=plan, answer=answer.strip(), count=count, confident=confident, uncertain=uncertain,
        stats=stats_rows, photos=photos, took_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
