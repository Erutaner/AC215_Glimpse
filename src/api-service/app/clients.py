"""Clients for the embedding service and ChromaDB, plus the concept vocabulary
vectors used to explain why a photo matched."""

from __future__ import annotations

import logging
import time
from functools import lru_cache

import chromadb
import httpx
import numpy as np

from . import config

log = logging.getLogger("glimpse.api.clients")


class EmbedClient:
    def __init__(self, base_url: str = config.EMBED_SERVICE_URL):
        self.http = httpx.Client(base_url=base_url, timeout=120.0)
        self.info: dict = {}

    def wait_ready(self, retries: int = 60, delay: float = 3.0) -> dict:
        last = None
        for _ in range(retries):
            try:
                r = self.http.get("/health")
                if r.status_code == 200:
                    self.info = r.json()
                    return self.info
            except httpx.HTTPError as e:
                last = e
            time.sleep(delay)
        raise RuntimeError(f"embedding service not ready: {last}")

    @property
    def model_name(self) -> str:
        return f"{self.info.get('model')}/{self.info.get('pretrained')}" if self.info else "unknown"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        r = self.http.post("/embed/text", json={"texts": texts})
        r.raise_for_status()
        return np.asarray(r.json()["embeddings"], dtype=np.float32)

    @lru_cache(maxsize=2048)
    def embed_text_cached(self, text: str) -> tuple[float, ...]:
        return tuple(float(x) for x in self.embed_texts([text])[0])

    def embed_text(self, text: str) -> np.ndarray:
        return np.asarray(self.embed_text_cached(text), dtype=np.float32)

    def embed_image_bytes(self, data: bytes, filename: str = "upload.jpg") -> np.ndarray:
        r = self.http.post("/embed/image", files={"files": (filename, data)})
        r.raise_for_status()
        body = r.json()
        if body.get("errors"):
            raise ValueError(body["errors"][0].get("error", "embedding failed"))
        return np.asarray(body["items"][0]["embedding"], dtype=np.float32)


class VectorStore:
    def __init__(self, host: str = config.CHROMA_HOST, port: int = config.CHROMA_PORT, name: str = config.CHROMA_COLLECTION):
        last: Exception | None = None
        for _ in range(30):
            try:
                self.client = chromadb.HttpClient(host=host, port=port)
                self.client.heartbeat()
                break
            except Exception as e:
                last = e
                time.sleep(2)
        else:
            raise RuntimeError(f"ChromaDB not reachable: {last}")
        self.collection = self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.collection.count()

    def query(self, vector: np.ndarray, k: int, where: dict | None) -> list[tuple[str, float]]:
        """Returns (photo_id, cosine similarity) sorted best first."""
        n = max(1, min(k, max(1, self.collection.count())))
        res = self.collection.query(query_embeddings=[vector.tolist()], n_results=n, where=where, include=["distances"])
        ids = res["ids"][0] if res["ids"] else []
        dists = res["distances"][0] if res.get("distances") else []
        return [(pid, float(1.0 - d)) for pid, d in zip(ids, dists)]

    def get_vectors(self, ids: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            res = self.collection.get(ids=chunk, include=["embeddings"])
            for pid, emb in zip(res["ids"], res["embeddings"]):
                out[pid] = np.asarray(emb, dtype=np.float32)
        return out

    def vectors_where(self, where: dict | None) -> tuple[list[str], np.ndarray]:
        ids: list[str] = []
        vecs: list[np.ndarray] = []
        offset = 0
        while True:
            res = self.collection.get(where=where, include=["embeddings"], limit=1000, offset=offset)
            if not res["ids"]:
                break
            ids.extend(res["ids"])
            vecs.append(np.asarray(res["embeddings"], dtype=np.float32))
            offset += len(res["ids"])
            if len(res["ids"]) < 1000:
                break
        return ids, (np.concatenate(vecs) if vecs else np.zeros((0, 512), dtype=np.float32))

    def set_deleted(self, ids: list[str], deleted: bool) -> None:
        if ids:
            self.collection.update(ids=ids, metadatas=[{"deleted": deleted} for _ in ids])

    def upsert(self, photo_id: str, vector: np.ndarray, metadata: dict) -> None:
        self.collection.upsert(ids=[photo_id], embeddings=[vector.tolist()], metadatas=[metadata])


class ConceptIndex:
    """Vocabulary prompts embedded once; used to highlight matched tags."""

    def __init__(self, embed: EmbedClient, vocabulary: list[str]):
        self.labels = vocabulary
        self.vectors = embed.embed_texts([config.CONCEPT_PROMPT_TEMPLATE.format(c) for c in vocabulary])
        self.index = {label: i for i, label in enumerate(vocabulary)}

    def matched(self, query_vec: np.ndarray, tags: list[str], threshold: float = 0.80) -> list[str]:
        """Tags whose prompt vector is close to the query, relative to the best tag."""
        if not tags:
            return []
        sims = []
        for t in tags:
            i = self.index.get(t)
            sims.append(float(self.vectors[i] @ query_vec) if i is not None else -1.0)
        best = max(sims)
        if best <= 0:
            return []
        return [t for t, s in zip(tags, sims) if s >= best * threshold and s > 0.2]
