"""Embedding cache.

Encoding 5,000 images with ViT-L/14 takes minutes; re-running statistics or
a new slice should not repeat it. Entries are keyed by the encoder
fingerprint (architecture, weights, checkpoint hash, library version) and
the data fingerprint (the DVC md5 of the manifest), so a changed model or a
new data version can never reuse stale vectors. The cache root can be a
local folder or a bucket path such as gs://glimpse-cache/embeddings.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np


class EmbeddingCache:
    def __init__(self, root: str | None):
        self.root = root
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(encoder_fp: str, data_fp: str, kind: str) -> str:
        payload = json.dumps({"encoder": encoder_fp, "data": data_fp, "kind": kind}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def _path(self, key: str) -> str:
        return f"{self.root.rstrip('/')}/{key}.npy"

    def get(self, key: str) -> np.ndarray | None:
        if not self.root:
            return None
        path = self._path(key)
        try:
            if "://" in path:
                import fsspec

                with fsspec.open(path, "rb") as f:
                    arr = np.load(io.BytesIO(f.read()))
            else:
                if not Path(path).exists():
                    raise FileNotFoundError(path)
                arr = np.load(path)
        except FileNotFoundError:
            self.misses += 1
            return None
        self.hits += 1
        return arr

    def put(self, key: str, arr: np.ndarray) -> None:
        if not self.root:
            return
        path = self._path(key)
        buf = io.BytesIO()
        np.save(buf, np.asarray(arr, dtype=np.float32))
        if "://" in path:
            import fsspec

            with fsspec.open(path, "wb") as f:
                f.write(buf.getvalue())
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(path + ".tmp")
            tmp.write_bytes(buf.getvalue())
            tmp.replace(path)

    def get_or_compute(self, key: str, compute) -> tuple[np.ndarray, bool]:
        arr = self.get(key)
        if arr is not None:
            return arr, True
        arr = compute()
        self.put(key, arr)
        return arr, False
