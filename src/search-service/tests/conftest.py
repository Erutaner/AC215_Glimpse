"""Shared fakes: a deterministic bag-of-words encoder and a small index.

The tests never load torch or the real model, so they run in seconds in CI.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

DIM = 64


class FakeEncoder:
    """Embeds text as the normalised sum of one fixed random vector per word."""

    name = "fake"
    arch = "fake"
    device = "cpu"
    preprocess = object()

    def _word(self, word: str) -> np.ndarray:
        seed = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        out = np.stack([sum((self._word(w) for w in t.lower().split()), np.zeros(DIM, np.float32)) for t in texts])
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)

    def encode_pil(self, images: list) -> np.ndarray:
        # A fake "image" carries its caption in .info, so image and text vectors agree.
        return self.encode_texts([im.info["caption"] for im in images])


CAPTIONS = [
    ("coco_karpathy5k", "a red double decker bus on a street"),
    ("coco_karpathy5k", "a dog sleeping on a shoe rack"),
    ("coco_karpathy5k", "two people surfing a big wave"),
    ("textcaps_val", "a book titled ceo on a box"),
    ("textcaps_val", "a stop sign at an intersection"),
    ("textcaps_val", "a bottle of beer with a green label"),
]


@pytest.fixture
def encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def items() -> list[dict]:
    return [{"id": i, "image_id": f"img{i}", "source": s,
             "image_url": f"https://example.org/{i}.jpg", "caption": c} for i, (s, c) in enumerate(CAPTIONS)]


@pytest.fixture
def small_index(encoder, items):
    from search_service.index import SearchIndex

    vectors = encoder.encode_texts([c for _, c in CAPTIONS])
    return SearchIndex.build(vectors, items, m=8, ef_construction=40, ef_search=16)
