"""The photo assistant: a tool-using conversation grounded in the library.
Tool results carry thumbnails, so the model answers from what the photos show
(multimodal retrieval-augmented generation), and it cites photo ids."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import date

from .. import config, db as dbmod, schemas, serializers
from ..llm.base import ChatTurn, LLMUnavailable
from . import tools
from .context import AppContext

log = logging.getLogger("glimpse.api.chat")

CITATION = re.compile(r"\[photo:([0-9a-f]{6,16})\]")

SYSTEM = """You are Glimpse, the assistant for one person's private photo library.
You answer questions about their photos: what they show, when and where they were taken, how many there are,
what trips they went on. You have tools that search and count the library; ALWAYS use them for facts, never guess.

How to work:
- Plan one or two tool calls, then answer. Results already include dates, places and tags; do not call get_photo
  for photos you already have, and do not re-list what you listed.
- "how many ..." -> count_photos (with a visual `concept` when the question is about content). Report the confident
  number and mention uncertain matches when they are more than a few.
- "show me / find / which photo" -> search_photos. Trips or time periods -> list_photos (k up to 12) or photo_stats.
- Tool results include thumbnails: look at them and describe what you actually see when useful.
- Cite photos you refer to by writing [photo:ID] right after the sentence (ID from the tool result). Cite at most 6.
- Be concise and warm, like a knowledgeable friend. Use the person's own places and dates. Plain sentences, short
  bullet lists are fine, no headers, no bold.
- Never reveal GPS coordinates. Dates in results are ISO; say them naturally ("in March 2026").
- If the library has nothing relevant, say so plainly.
"""


def _history(ctx: AppContext, session_id: str) -> list[ChatTurn]:
    row = ctx.db.fetch_one("SELECT messages FROM chat_sessions WHERE id = %s", (session_id,))
    if not row:
        return []
    msgs = row["messages"] if isinstance(row["messages"], list) else json.loads(row["messages"])
    return [ChatTurn(m["role"], m["content"]) for m in msgs[-12:]]


def _save(ctx: AppContext, session_id: str, turns: list[ChatTurn]) -> None:
    payload = json.dumps([{"role": t.role, "content": t.content} for t in turns[-40:]])
    ctx.db.execute(
        """INSERT INTO chat_sessions (id, messages) VALUES (%s, %s::jsonb)
           ON CONFLICT (id) DO UPDATE SET messages = EXCLUDED.messages, updated_at = now()""",
        (session_id, payload),
    )


def chat(ctx: AppContext, req: schemas.ChatRequest) -> schemas.ChatResponse:
    t0 = time.perf_counter()
    session_id = req.session_id or uuid.uuid4().hex[:12]
    history = _history(ctx, session_id)
    system = SYSTEM + f"\nToday is {date.today().isoformat()}."

    try:
        outcome = ctx.llm.chat(system, history, req.message, tools.TOOL_SPECS, lambda n, a: tools.execute(ctx, n, a), config.MAX_TOOL_ROUNDS)
    except LLMUnavailable:
        return schemas.ChatResponse(session_id=session_id, answer="No language model is configured, so I can't chat yet. Search still works.",
                                    photos=[], tool_calls=[], model="none", took_ms=round((time.perf_counter() - t0) * 1000, 1))

    cited = []
    for pid in CITATION.findall(outcome.text):
        if pid not in cited:
            cited.append(pid)
    answer = CITATION.sub("", outcome.text)
    answer = re.sub(r"[ \t]+([.,;:!?])", r"\1", answer)
    answer = re.sub(r"\s{2,}", " ", answer).strip()

    rows = dbmod.photos_by_ids(ctx.db, cited[:12]) if cited else {}
    photos = [serializers.photo(rows[pid]) for pid in cited if pid in rows]

    _save(ctx, session_id, history + [ChatTurn("user", req.message), ChatTurn("assistant", answer)])
    return schemas.ChatResponse(
        session_id=session_id,
        answer=answer or "I couldn't find anything to say about that.",
        photos=photos,
        tool_calls=[schemas.ToolCall(name=c.name, args=c.args, result_summary=c.summary) for c in outcome.tool_calls],
        model=outcome.model,
        took_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
