"""Retrieval ranks and metrics with several correct answers per query.

Text-to-image: each caption has exactly one correct image. Its rank is
1 + the number of images scored strictly higher than the correct one.

Image-to-text: each image has several correct captions (5 in COCO and
TextCaps). Its rank is the rank of its best-scored correct caption, i.e.
1 + the number of *wrong* captions scored higher than that best one.

Embeddings must be L2-normalised, so the dot product is cosine similarity.
Work is chunked so 5k images x 25k captions never sits in memory at once.
"""

from __future__ import annotations

import numpy as np

DEFAULT_KS = (1, 5, 10)


def _check(text_emb: np.ndarray, image_emb: np.ndarray, caption_image: np.ndarray) -> None:
    if text_emb.ndim != 2 or image_emb.ndim != 2:
        raise ValueError("embeddings must be 2-D arrays")
    if text_emb.shape[1] != image_emb.shape[1]:
        raise ValueError(f"dimension mismatch: text {text_emb.shape[1]} vs image {image_emb.shape[1]}")
    if len(caption_image) != len(text_emb):
        raise ValueError("caption_image must have one entry per caption")
    if caption_image.min() < 0 or caption_image.max() >= len(image_emb):
        raise ValueError("caption_image points outside the image list")


def t2i_ranks(text_emb: np.ndarray, image_emb: np.ndarray, caption_image: np.ndarray,
              chunk: int = 2048) -> np.ndarray:
    caption_image = np.asarray(caption_image)
    _check(text_emb, image_emb, caption_image)
    ranks = np.empty(len(text_emb), dtype=np.int64)
    img_t = image_emb.T.astype(np.float32, copy=False)
    for s in range(0, len(text_emb), chunk):
        e = min(s + chunk, len(text_emb))
        sims = text_emb[s:e].astype(np.float32, copy=False) @ img_t
        true = sims[np.arange(e - s), caption_image[s:e]]
        ranks[s:e] = 1 + (sims > true[:, None]).sum(axis=1)
    return ranks


def i2t_ranks(text_emb: np.ndarray, image_emb: np.ndarray, caption_image: np.ndarray,
              chunk: int = 512) -> np.ndarray:
    caption_image = np.asarray(caption_image)
    _check(text_emb, image_emb, caption_image)
    ranks = np.empty(len(image_emb), dtype=np.int64)
    txt_t = text_emb.T.astype(np.float32, copy=False)
    for s in range(0, len(image_emb), chunk):
        e = min(s + chunk, len(image_emb))
        sims = image_emb[s:e].astype(np.float32, copy=False) @ txt_t
        positive = caption_image[None, :] == np.arange(s, e)[:, None]
        if not positive.any(axis=1).all():
            missing = int(np.where(~positive.any(axis=1))[0][0]) + s
            raise ValueError(f"image {missing} has no captions")
        best_pos = np.where(positive, sims, -np.inf).max(axis=1)
        wrong = np.where(positive, -np.inf, sims)
        ranks[s:e] = 1 + (wrong > best_pos[:, None]).sum(axis=1)
    return ranks


def per_query(ranks: np.ndarray, ks=DEFAULT_KS) -> dict[str, np.ndarray]:
    """Per-query values whose mean is each metric (what the bootstrap resamples)."""
    out = {f"R@{k}": (ranks <= k).astype(np.float64) for k in ks}
    out["MRR"] = 1.0 / ranks.astype(np.float64)
    return out


def summarize(ranks: np.ndarray, ks=DEFAULT_KS) -> dict[str, float]:
    vals = {name: float(v.mean()) for name, v in per_query(ranks, ks).items()}
    vals["medR"] = float(np.median(ranks))
    vals["n"] = int(len(ranks))
    return vals
