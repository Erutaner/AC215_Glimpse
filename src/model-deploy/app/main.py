"""Glimpse embedding service.

Endpoints
---------
GET  /health              liveness + model info
GET  /models              same, plus the prompt template used for concepts
POST /embed/text          {"texts": [...]}                 -> unit vectors
POST /embed/image         multipart `files` or JSON {"paths": [...]} (paths are
                          relative to DATA_DIR)              -> unit vectors + aesthetic score
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from .encoder import ClipEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("glimpse.embed")

MODEL_NAME = os.environ.get("CLIP_MODEL", "ViT-B-32-quickgelu")
PRETRAINED = os.environ.get("CLIP_PRETRAINED", "openai")
DEVICE = os.environ.get("EMBED_DEVICE", "auto")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", Path(__file__).resolve().parent.parent / "weights"))
MAX_BATCH = int(os.environ.get("EMBED_MAX_BATCH", "256"))

encoder: ClipEncoder | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global encoder
    encoder = ClipEncoder(MODEL_NAME, PRETRAINED, DEVICE, WEIGHTS_DIR)
    yield


app = FastAPI(title="Glimpse embedding service", version="0.1.0", lifespan=lifespan)


class TextRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=4096)


class PathsRequest(BaseModel):
    paths: list[str] = Field(..., min_length=1, max_length=4096)


def _enc() -> ClipEncoder:
    if encoder is None:
        raise HTTPException(503, "model not loaded yet")
    return encoder


@app.get("/health")
def health():
    info = _enc().info()
    return {"status": "ok", **info.__dict__}


@app.get("/models")
def models():
    info = _enc().info()
    return {**info.__dict__, "concept_prompt_template": "a photo of {}"}


@app.post("/embed/text")
def embed_text(req: TextRequest):
    t0 = time.perf_counter()
    vecs = _enc().encode_texts(req.texts)
    return {
        "model": f"{MODEL_NAME}/{PRETRAINED}",
        "dim": int(vecs.shape[1]),
        "embeddings": vecs.tolist(),
        "took_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _resolve(rel: str) -> Path:
    p = (DATA_DIR / rel).resolve()
    if DATA_DIR.resolve() not in p.parents and p != DATA_DIR.resolve():
        raise HTTPException(400, f"path escapes data dir: {rel}")
    if not p.is_file():
        raise HTTPException(404, f"no such file: {rel}")
    return p


@app.post("/embed/image")
async def embed_image(request: Request, files: list[UploadFile] | None = File(default=None)):
    """Embed uploaded files (multipart) or files already on the data volume (JSON paths)."""
    enc = _enc()
    t0 = time.perf_counter()
    names: list[str] = []
    images = []
    errors: list[dict] = []

    content_type = request.headers.get("content-type", "")
    if content_type.startswith("application/json"):
        body = PathsRequest.model_validate(await request.json())
        if len(body.paths) > MAX_BATCH:
            raise HTTPException(413, f"at most {MAX_BATCH} paths per request")
        for rel in body.paths:
            try:
                images.append(enc.load_image(_resolve(rel)))
                names.append(rel)
            except HTTPException as e:
                errors.append({"path": rel, "error": e.detail})
            except Exception as e:  # corrupt image etc.
                errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    else:
        if not files:
            raise HTTPException(400, "send multipart `files` or a JSON body with `paths`")
        if len(files) > MAX_BATCH:
            raise HTTPException(413, f"at most {MAX_BATCH} files per request")
        for f in files:
            try:
                images.append(enc.load_image(await f.read()))
                names.append(f.filename or "")
            except Exception as e:
                errors.append({"path": f.filename, "error": f"{type(e).__name__}: {e}"})

    vecs, aesthetic = enc.encode_images(images)
    items = []
    for i, name in enumerate(names):
        items.append(
            {
                "index": i,
                "name": name,
                "embedding": vecs[i].tolist(),
                "aesthetic": float(aesthetic[i]) if aesthetic is not None else None,
            }
        )
    return {
        "model": f"{MODEL_NAME}/{PRETRAINED}",
        "dim": int(enc.dim),
        "items": items,
        "errors": errors,
        "took_ms": round((time.perf_counter() - t0) * 1000, 1),
        "device": enc.device,
    }
