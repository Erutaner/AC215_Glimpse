"""Shared fixtures: a tiny synthetic dataset and fake encoders.

The "color" dataset has solid-colour squares, five captions each. The
`color-oracle` encoder maps an image to its nearest colour and a caption to
the colour word it names, so it retrieves perfectly. `color-random` returns
random vectors. Neither needs torch or a download, so the whole pipeline is
tested on CPU in seconds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glimpse_eval import models

COLORS = {
    "red": (220, 30, 30), "green": (30, 180, 60), "blue": (30, 60, 220), "yellow": (240, 220, 40),
    "purple": (130, 40, 160), "orange": (245, 140, 20), "pink": (245, 150, 190), "brown": (120, 70, 30),
    "gray": (128, 128, 128), "cyan": (40, 210, 220), "black": (15, 15, 15), "white": (245, 245, 245),
}
NAMES = list(COLORS)
TEMPLATES = ["a {} square", "a plain {} picture", "something {}", "the colour {}", "a {} sign that says hi"]


class ColorOracle:
    calls = {"images": 0, "texts": 0}

    def __init__(self, checkpoint=None, **_):
        self.name = "color-oracle"
        self.fingerprint = "fake:color-oracle:v1"

    def encode_images(self, paths):
        ColorOracle.calls["images"] += 1
        out = np.zeros((len(paths), len(NAMES)), dtype=np.float32)
        ref = np.array([COLORS[n] for n in NAMES], dtype=np.float32)
        for i, p in enumerate(paths):
            mean = np.asarray(models.open_image(p), dtype=np.float32).reshape(-1, 3).mean(0)
            out[i, int(np.argmin(((ref - mean) ** 2).sum(1)))] = 1.0
        return out

    def encode_texts(self, texts):
        ColorOracle.calls["texts"] += 1
        out = np.zeros((len(texts), len(NAMES)), dtype=np.float32)
        for i, t in enumerate(texts):
            for j, n in enumerate(NAMES):
                if f" {n} " in f" {t} ":
                    out[i, j] = 1.0
        return models.l2_normalize(out + 1e-6)


class ColorRandom:
    def __init__(self, checkpoint=None, **_):
        self.name = "color-random"
        self.fingerprint = "fake:color-random:v1"
        self.rng = np.random.default_rng(123)

    def encode_images(self, paths):
        return models.l2_normalize(self.rng.normal(size=(len(paths), 16)))

    def encode_texts(self, texts):
        return models.l2_normalize(self.rng.normal(size=(len(texts), 16)))


models.register("color-oracle", ColorOracle)
models.register("color-random", ColorRandom)


@pytest.fixture
def color_manifest(tmp_path: Path) -> Path:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    lines = []
    for n in NAMES:
        Image.new("RGB", (32, 32), COLORS[n]).save(img_dir / f"{n}.png")
        caps = [t.format(n) for t in TEMPLATES]
        lines.append({"image_id": n, "image": f"images/{n}.png", "captions": caps,
                      "caption_meta": [{"mentions_text": "says" in c} for c in caps]})
    path = tmp_path / "color.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    return path
