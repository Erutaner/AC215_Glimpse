"""The photo index: HNSW over L2-normalised embeddings, plus per-photo metadata.

Vectors are unit length, so inner product equals cosine similarity and the
index uses the inner-product metric. HNSW (faiss.IndexHNSWFlat) answers a
query in well under a millisecond at 30k photos; `exact_search` is the
brute-force reference used to measure how many true neighbours HNSW finds.

On disk an index is a folder:

    index.faiss   the HNSW graph and vectors
    items.jsonl   one line per vector, in index order
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

INDEX_FILE = "index.faiss"
ITEMS_FILE = "items.jsonl"


@dataclass
class Hit:
    rank: int
    score: float
    item: dict


@dataclass
class SearchIndex:
    index: object
    items: list[dict]
    params: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    @property
    def dim(self) -> int:
        return int(self.index.d)

    @classmethod
    def build(cls, vectors: np.ndarray, items: list[dict], m: int = 32,
              ef_construction: int = 200, ef_search: int = 128) -> "SearchIndex":
        import faiss

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if len(vectors) != len(items):
            raise ValueError(f"{len(vectors)} vectors but {len(items)} items")
        index = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
        t = time.perf_counter()
        index.add(vectors)
        params = {"type": "HNSW", "library": f"faiss {faiss.__version__}", "metric": "inner_product",
                  "M": m, "ef_construction": ef_construction, "ef_search": ef_search,
                  "build_seconds": round(time.perf_counter() - t, 2)}
        return cls(index=index, items=list(items), params=params)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k (scores, positions) for each query row; positions are -1 when fewer exist."""
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        k = max(1, min(k, self.size))
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = max(self.params.get("ef_search", 128), k)
        return self.index.search(queries, k)

    def query(self, vector: np.ndarray, k: int, sources: set[str] | None = None) -> list[Hit]:
        """Top-k photos for one query vector, optionally only from some sources."""
        fetch = k if not sources else min(self.size, k * 8)
        scores, positions = self.search(vector, fetch)
        hits: list[Hit] = []
        for score, pos in zip(scores[0], positions[0]):
            if pos < 0:
                continue
            item = self.items[pos]
            if sources and item.get("source") not in sources:
                continue
            hits.append(Hit(rank=len(hits) + 1, score=float(score), item=item))
            if len(hits) == k:
                break
        return hits

    def save(self, folder: str | Path) -> Path:
        import faiss

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / INDEX_FILE))
        with (folder / ITEMS_FILE).open("w") as f:
            for item in self.items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return folder

    @classmethod
    def load(cls, folder: str | Path, params: dict | None = None) -> "SearchIndex":
        import faiss

        folder = Path(folder)
        index = faiss.read_index(str(folder / INDEX_FILE))
        with (folder / ITEMS_FILE).open() as f:
            items = [json.loads(line) for line in f if line.strip()]
        if len(items) != index.ntotal:
            raise ValueError(f"{folder}: {index.ntotal} vectors but {len(items)} items")
        return cls(index=index, items=items, params=dict(params or {}))


def exact_search(gallery: np.ndarray, queries: np.ndarray, k: int, chunk: int = 4096) -> np.ndarray:
    """Positions of the exact top-k by inner product (brute force, in chunks)."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        sims = queries[s:s + chunk] @ gallery.T
        top = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
        order = np.take_along_axis(sims, top, axis=1).argsort(axis=1)[:, ::-1]
        out[s:s + chunk] = np.take_along_axis(top, order, axis=1)
    return out


def recall_at_k_vs_exact(index: SearchIndex, gallery: np.ndarray, queries: np.ndarray, k: int = 10) -> float:
    """Share of the exact top-k neighbours that HNSW also returns (1.0 = no loss)."""
    truth = exact_search(gallery, queries, k)
    _, approx = index.search(queries, k)
    found = sum(len(set(t) & set(a)) for t, a in zip(truth, approx))
    return found / truth.size


def query_latency_ms(index: SearchIndex, queries: np.ndarray, k: int = 10) -> dict:
    """Single-query latency of the index alone (no text encoding), in ms."""
    times = []
    for q in queries:
        t = time.perf_counter()
        index.search(q[None, :], k)
        times.append((time.perf_counter() - t) * 1000)
    arr = np.asarray(times)
    return {"queries": len(arr), "k": k, "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3), "mean": round(float(arr.mean()), 3)}
