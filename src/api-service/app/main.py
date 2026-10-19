"""Glimpse API service."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config, vocabulary
from .clients import ConceptIndex, EmbedClient, VectorStore
from .db import Database
from .llm import build_llm
from .routers import router
from .services.context import AppContext

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("glimpse.api")
for noisy in ("httpx", "httpcore", "chromadb", "google_genai.models", "google_genai._api_client"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = Database()
    db.open()
    embed = EmbedClient()
    embed.wait_ready()
    store = VectorStore()
    concepts = ConceptIndex(embed, vocabulary.VOCABULARY)
    llm = build_llm()
    app.state.ctx = AppContext(db=db, embed=embed, store=store, concepts=concepts, llm=llm)
    log.info("API ready: %d vectors in Chroma, embed=%s, llm=%s", store.count(), embed.model_name, llm.name)
    yield
    db.close()


app = FastAPI(title="Glimpse API", version="0.1.0", lifespan=lifespan,
              description="Natural-language photo search, statistics, duplicate cleanup, collections and a photo assistant.")

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/health")
def health():
    ctx: AppContext | None = getattr(app.state, "ctx", None)
    if ctx is None:
        return {"status": "starting"}
    try:
        ctx.db.fetch_one("SELECT 1")
        vectors = ctx.store.count()
    except Exception as e:  # pragma: no cover
        return {"status": "degraded", "error": str(e)}
    return {"status": "ok", "vectors": vectors, "embed_model": ctx.embed.model_name, "llm": ctx.llm.name}
