"""HTTP client for the embedding service (src/model-deploy)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx
import numpy as np

from . import config

log = logging.getLogger("glimpse.processor.embed")


@dataclass
class ImageEmbedding:
    path: str
    vector: np.ndarray
    aesthetic: float | None


class EmbedClient:
    def __init__(self, base_url: str = config.EMBED_SERVICE_URL, timeout: float = 600.0):
        self.base_url = base_url
        self.http = httpx.Client(base_url=base_url, timeout=timeout)

    def wait_ready(self, retries: int = 60, delay: float = 3.0) -> dict:
        last = None
        for _ in range(retries):
            try:
                r = self.http.get("/health")
                if r.status_code == 200:
                    info = r.json()
                    log.info("embedding service ready: %s/%s on %s (dim %s)", info.get("model"), info.get("pretrained"), info.get("device"), info.get("dim"))
                    return info
            except httpx.HTTPError as e:
                last = e
            time.sleep(delay)
        raise RuntimeError(f"embedding service not ready: {last}")

    def model_name(self) -> str:
        info = self.http.get("/health").json()
        return f"{info.get('model')}/{info.get('pretrained')}"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        r = self.http.post("/embed/text", json={"texts": texts})
        r.raise_for_status()
        return np.asarray(r.json()["embeddings"], dtype=np.float32)

    def embed_paths(self, rel_paths: list[str]) -> tuple[list[ImageEmbedding], list[dict]]:
        """rel_paths are relative to the shared /data volume."""
        r = self.http.post("/embed/image", json={"paths": rel_paths})
        r.raise_for_status()
        body = r.json()
        items = [ImageEmbedding(it["name"], np.asarray(it["embedding"], dtype=np.float32), it.get("aesthetic")) for it in body["items"]]
        return items, body.get("errors", [])
