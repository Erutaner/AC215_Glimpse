"""ChromaDB access for image vectors."""

from __future__ import annotations

import logging
import time
from typing import Any

import chromadb
import numpy as np

from . import config

log = logging.getLogger("glimpse.processor.chroma")


class VectorStore:
    def __init__(self, host: str = config.CHROMA_HOST, port: int = config.CHROMA_PORT, name: str = config.CHROMA_COLLECTION):
        last: Exception | None = None
        for _ in range(30):
            try:
                self.client = chromadb.HttpClient(host=host, port=port)
                self.client.heartbeat()
                break
            except Exception as e:  # server still starting
                last = e
                time.sleep(2)
        else:
            raise RuntimeError(f"ChromaDB not reachable: {last}")
        self.collection = self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        log.info("chroma collection %r has %d vectors", name, self.collection.count())

    @staticmethod
    def clean_metadata(meta: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in meta.items() if v is not None and isinstance(v, (str, int, float, bool))}

    def upsert(self, ids: list[str], vectors: np.ndarray, metadatas: list[dict[str, Any]]) -> None:
        if not ids:
            return
        self.collection.upsert(ids=ids, embeddings=vectors.tolist(), metadatas=[self.clean_metadata(m) for m in metadatas])

    def update_metadata(self, ids: list[str], metadatas: list[dict[str, Any]]) -> None:
        if not ids:
            return
        for i in range(0, len(ids), 500):
            self.collection.update(ids=ids[i : i + 500], metadatas=[self.clean_metadata(m) for m in metadatas[i : i + 500]])

    def all_vectors(self) -> tuple[list[str], np.ndarray]:
        n = self.collection.count()
        if n == 0:
            return [], np.zeros((0, 1), dtype=np.float32)
        ids: list[str] = []
        vecs: list[np.ndarray] = []
        offset = 0
        while offset < n:
            page = self.collection.get(include=["embeddings"], limit=1000, offset=offset)
            if not page["ids"]:
                break
            ids.extend(page["ids"])
            vecs.append(np.asarray(page["embeddings"], dtype=np.float32))
            offset += len(page["ids"])
        return ids, np.concatenate(vecs) if vecs else np.zeros((0, 1), dtype=np.float32)
