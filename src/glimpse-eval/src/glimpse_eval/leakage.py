"""Train/eval leakage check.

If an image used for fine-tuning also appears in an evaluation split, the
fine-tuned model's score is inflated. We look for two kinds of overlap:

* exact duplicates: identical file bytes (SHA-256);
* near duplicates: the same photo re-encoded, resized or lightly edited,
  found with a 64-bit difference hash (dHash) and a Hamming-distance
  threshold.

The pairwise comparison is vectorised in blocks, so 22k train x 3k eval
images (66M pairs) runs in seconds.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .models import open_image

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256_file(path: str) -> str:
    if "://" in path:
        import fsspec

        with fsspec.open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dhash(path: str, size: int = 8) -> int:
    """64-bit difference hash: compare neighbouring pixels of a 9x8 thumbnail."""
    img = open_image(path).convert("L").resize((size + 1, size))
    px = np.asarray(img, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _hashes(paths: list[str], workers: int = 8) -> tuple[list[str], np.ndarray]:
    with ThreadPoolExecutor(workers) as pool:
        shas = list(pool.map(sha256_file, paths))
        dh = list(pool.map(dhash, paths))
    return shas, np.array(dh, dtype=np.uint64)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two arrays of 64-bit hashes."""
    x = (a[:, None] ^ b[None, :]).astype(">u8")
    return _POPCOUNT[x.view(np.uint8).reshape(len(a), len(b), 8)].sum(axis=2)


def find_leaks(train_paths: list[str], eval_paths: list[str], max_distance: int = 4,
               block: int = 256, workers: int = 8) -> dict:
    train_sha, train_dh = _hashes(train_paths, workers)
    eval_sha, eval_dh = _hashes(eval_paths, workers)

    by_sha: dict[str, list[int]] = {}
    for i, s in enumerate(train_sha):
        by_sha.setdefault(s, []).append(i)
    exact = [(i, j) for j, s in enumerate(eval_sha) for i in by_sha.get(s, [])]
    exact_set = set(exact)

    near = []
    for s in range(0, len(eval_dh), block):
        d = hamming(eval_dh[s:s + block], train_dh)
        js, is_ = np.nonzero(d <= max_distance)
        for j, i in zip(js.tolist(), is_.tolist()):
            if (i, s + j) not in exact_set:
                near.append((i, s + j, int(d[j, i])))

    return {
        "n_train": len(train_paths),
        "n_eval": len(eval_paths),
        "max_distance": max_distance,
        "exact": [{"train": train_paths[i], "eval": eval_paths[j]} for i, j in exact],
        "near": [{"train": train_paths[i], "eval": eval_paths[j], "distance": d} for i, j, d in near],
        "leaked_eval_images": sorted({eval_paths[j] for _, j in exact} | {eval_paths[j] for _, j, _ in near}),
    }
