"""HTTP API: natural-language photo search with the fine-tuned model.

    uvicorn search_service.api:app --host 0.0.0.0 --port 8080

At start-up the service downloads the index bundle named by INDEX_URI (see
build_index), loads the text encoder from it and the HNSW index, and only
then accepts requests. Interactive documentation is served at /docs.

Environment:
    INDEX_URI              bundle folder, gs://... or a local path (required)
    GOOGLE_CLOUD_PROJECT   links each request's log entries to its trace
    BUNDLE_DIR             where to put the downloaded bundle (default /tmp/bundle)
    MAX_K                  largest k a request may ask for (default 50)
    FEEDBACK_DB            SQLite file for result feedback (default /tmp/glimpse-feedback.sqlite3)

Every response carries an X-Request-ID header: the caller's X-Request-ID if it
sent a usable one (the frontend's nginx always does), otherwise a new id. The
same id is the `request_id` field of the request's log entry, so one search can
be followed from the browser through nginx to this service's logs.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from . import __version__, logs, storage
from .feedback import FeedbackStore
from .index import SearchIndex

log = logging.getLogger("glimpse.search.api")

MAX_K = int(os.environ.get("MAX_K", "50"))
MAX_QUERY_CHARS = 500
DEFAULT_FEEDBACK_DB = "/tmp/glimpse-feedback.sqlite3"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def request_id_from(header: str | None) -> str:
    """The caller's X-Request-ID if it is a plain token, otherwise a new random id."""
    if header and _REQUEST_ID.match(header):
        return header
    return uuid.uuid4().hex


@dataclass
class Engine:
    """What a request needs: the query encoder, the index and the bundle description."""

    encoder: object
    index: SearchIndex
    bundle: dict = field(default_factory=dict)
    loaded_at: float = field(default_factory=time.time)
    load_seconds: float = 0.0


def load_engine(index_uri: str, bundle_dir: str | Path = "/tmp/bundle") -> Engine:
    """Download a bundle and load it (the text encoder file is deleted once loaded)."""
    from .model import load_encoder

    t = time.perf_counter()
    work = Path(bundle_dir)
    bundle = storage.read_json(storage.join(index_uri, "bundle.json"))
    for name in ("index.faiss", "items.jsonl", "text_encoder.pt"):
        storage.fetch(storage.join(index_uri, name), work / name)
    try:
        import torch

        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except ImportError:
        pass
    encoder = load_encoder(bundle["model"]["name"], work / "text_encoder.pt", device="cpu", text_only=True)
    (work / "text_encoder.pt").unlink(missing_ok=True)  # /tmp on Cloud Run is memory
    index = SearchIndex.load(work, params=bundle.get("index"))
    seconds = time.perf_counter() - t
    log.info("loaded bundle %s: %d photos, model %s in %.1fs", index_uri, index.size, bundle["model"]["name"],
             seconds, extra={"event": "startup", "index_uri": index_uri, "photos": index.size,
                             "model": bundle["model"]["name"], "load_seconds": round(seconds, 2)})
    return Engine(encoder=encoder, index=index, bundle=bundle, load_seconds=seconds)


# ------------------------------------------------------------------- schemas

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS,
                       description="What the photo shows, in your own words",
                       examples=["a red double-decker bus on a city street"])
    k: int = Field(10, ge=1, le=MAX_K, description="How many photos to return")
    sources: list[str] | None = Field(None, description="Only photos from these sets, e.g. ['coco_karpathy5k']")


class Photo(BaseModel):
    rank: int
    score: float = Field(..., description="Cosine similarity between the query and the photo")
    image_id: str
    source: str
    image_url: str
    caption: str = Field("", description="A reference caption of the photo (not used for ranking)")


class Timing(BaseModel):
    encode_ms: float
    search_ms: float
    total_ms: float


class SearchResponse(BaseModel):
    query: str
    k: int
    model: str
    index: str
    photos_searched: int
    took: Timing
    results: list[Photo]
    request_id: str = Field("", description="The X-Request-ID of this request, as written to the logs")


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1, max_length=128, description="request_id of the search being rated")
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS)
    image_id: str = Field(..., min_length=1, max_length=200)
    image_url: str = Field("", max_length=2000)
    source: str = Field("", max_length=100)
    rank: int | None = Field(None, ge=1, le=1000)
    vote: Literal["up", "down"] = Field(..., description="'up' = useful result, 'down' = not useful")


class Feedback(BaseModel):
    id: int
    created_at: str
    request_id: str
    query: str
    image_id: str
    image_url: str
    source: str
    rank: int | None
    vote: str
    index_name: str = Field(..., description="Index bundle that ranked the photo")
    collection_version: str = Field(..., description="Collection version of that bundle ('' before MS4 bundles)")


class FeedbackList(BaseModel):
    count: int
    totals: dict[str, int]
    items: list[Feedback]


# ----------------------------------------------------------------------- app

def create_app(loader: Callable[[], Engine] | None = None) -> FastAPI:
    """`loader` builds the Engine at start-up; tests pass a small fake one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logs.setup()
        if loader is not None:
            app.state.engine = loader()
        else:
            uri = os.environ.get("INDEX_URI")
            if not uri:
                raise RuntimeError("INDEX_URI is not set: point it at an index bundle (see build_index)")
            app.state.engine = load_engine(uri, os.environ.get("BUNDLE_DIR", "/tmp/bundle"))
        app.state.feedback = FeedbackStore(os.environ.get("FEEDBACK_DB", DEFAULT_FEEDBACK_DB))
        yield
        app.state.feedback.close()

    app = FastAPI(title="Glimpse search API", version=__version__, lifespan=lifespan,
                  description="Find photos by describing them. Text queries are embedded with the "
                              "fine-tuned SigLIP model and matched against an HNSW index of photo embeddings.")
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        start = time.perf_counter()
        request.state.log = {}
        request.state.request_id = rid = request_id_from(request.headers.get("x-request-id"))
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            latency = (time.perf_counter() - start) * 1000
            if request.url.path != "/health":
                level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
                log.log(level, "%s %s %d %.1fms", request.method, request.url.path, status, latency, extra={
                    "event": "request", "path": request.url.path, "status": status,
                    "latency_ms": round(latency, 2), "request_id": rid,
                    "httpRequest": {"requestMethod": request.method, "requestUrl": str(request.url),
                                    "status": status, "latency": f"{latency / 1000:.4f}s",
                                    "userAgent": request.headers.get("user-agent", "")},
                    **request.state.log,
                    **logs.trace_field(request.headers.get("x-cloud-trace-context"), project)})

    def engine(request: Request) -> Engine:
        eng = getattr(request.app.state, "engine", None)
        if eng is None:
            raise HTTPException(503, "index not loaded yet")
        return eng

    @app.get("/health", summary="Liveness check", tags=["service"])
    def health():
        return {"status": "ok"}

    @app.get("/v1/info", summary="Model, index and data behind the service", tags=["service"])
    def info(request: Request):
        eng = engine(request)
        b = eng.bundle
        return {
            "service_version": __version__,
            "model": b.get("model", {}),
            "index": {"name": b.get("name", ""), "photos": eng.index.size, "dim": eng.index.dim,
                      "photos_per_source": b.get("photos_per_source", {}), **(b.get("index") or {})},
            "built": b.get("created", ""),
            "stats": b.get("stats", {}),
            "loaded_seconds_ago": round(time.time() - eng.loaded_at, 1),
            "load_seconds": round(eng.load_seconds, 2),
        }

    def run_search(request: Request, query: str, k: int, sources: list[str] | None) -> SearchResponse:
        eng = engine(request)
        query = query.strip()
        if not query:
            raise HTTPException(422, "query is empty")
        t0 = time.perf_counter()
        vector = eng.encoder.encode_texts([query])
        t1 = time.perf_counter()
        hits = eng.index.query(vector[0], k, sources=set(sources) if sources else None)
        t2 = time.perf_counter()
        timing = Timing(encode_ms=round((t1 - t0) * 1000, 2), search_ms=round((t2 - t1) * 1000, 3),
                        total_ms=round((t2 - t0) * 1000, 2))
        request.state.log.update({"query": query[:200], "k": k, "results": len(hits),
                                  "top_score": round(hits[0].score, 4) if hits else None,
                                  "encode_ms": timing.encode_ms, "search_ms": timing.search_ms})
        return SearchResponse(
            query=query, k=k, model=eng.bundle.get("model", {}).get("name", ""), index=eng.bundle.get("name", ""),
            photos_searched=eng.index.size, took=timing, request_id=request.state.request_id,
            results=[Photo(rank=h.rank, score=round(h.score, 5), image_id=str(h.item.get("image_id", "")),
                           source=h.item.get("source", ""), image_url=h.item.get("image_url", ""),
                           caption=h.item.get("caption", "")) for h in hits])

    @app.post("/v1/search", response_model=SearchResponse, summary="Search photos by description", tags=["search"])
    def search(body: SearchRequest, request: Request):
        return run_search(request, body.query, body.k, body.sources)

    @app.get("/v1/search", response_model=SearchResponse, summary="Search photos (query string form)",
             tags=["search"])
    def search_get(request: Request,
                   q: str = Query(..., min_length=1, max_length=MAX_QUERY_CHARS, description="What the photo shows"),
                   k: int = Query(10, ge=1, le=MAX_K),
                   source: list[str] | None = Query(None, description="Repeat to allow several sets")):
        return run_search(request, q, k, source)

    @app.post("/v1/feedback", response_model=Feedback, status_code=201, tags=["feedback"],
              summary="Record whether a search result was useful")
    def add_feedback(body: FeedbackRequest, request: Request):
        eng = engine(request)
        saved = request.app.state.feedback.add(
            **body.model_dump(), index_name=eng.bundle.get("name", ""),
            collection_version=(eng.bundle.get("collection") or {}).get("version", ""))
        log.info("feedback %s on %s for request %s", body.vote, body.image_id, body.request_id, extra={
            "event": "feedback", "feedback_id": saved["id"], "vote": body.vote, "image_id": body.image_id,
            "rank": body.rank, "search_request_id": body.request_id, "query": body.query[:200],
            "index_name": saved["index_name"], "collection_version": saved["collection_version"]})
        return saved

    @app.get("/v1/feedback", response_model=FeedbackList, tags=["feedback"], summary="Most recent feedback first")
    def list_feedback(request: Request, limit: int = Query(50, ge=1, le=500),
                      request_id: str | None = Query(None, max_length=128, description="Only votes on this search")):
        store: FeedbackStore = request.app.state.feedback
        items = store.recent(limit, request_id)
        return FeedbackList(count=len(items), totals=store.counts(), items=items)

    return app


app = create_app()
