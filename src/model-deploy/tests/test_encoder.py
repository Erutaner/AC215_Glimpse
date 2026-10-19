"""Smoke tests for the embedding service. The model test loads real CLIP
weights, so it only runs when GLIMPSE_RUN_MODEL_TESTS=1."""

import io
import os

import numpy as np
import pytest
from PIL import Image

from app.encoder import ClipEncoder, pick_device


def _png_bytes(color=(200, 30, 30), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_pick_device_respects_explicit_choice():
    assert pick_device("cpu") == "cpu"
    assert pick_device("auto") in {"cpu", "cuda"}


def test_load_image_from_bytes_is_rgb():
    img = ClipEncoder.load_image(_png_bytes())
    assert img.mode == "RGB"
    assert img.size == (64, 48)


@pytest.mark.skipif(os.environ.get("GLIMPSE_RUN_MODEL_TESTS") != "1", reason="loads real weights")
def test_text_and_image_embeddings_are_unit_vectors(tmp_path):
    enc = ClipEncoder("ViT-B-32", "openai", "cpu", tmp_path)
    t = enc.encode_texts(["a photo of a dog", "a photo of a cat"])
    assert t.shape == (2, enc.dim)
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-3)
    v, _ = enc.encode_images([ClipEncoder.load_image(_png_bytes())])
    assert v.shape == (1, enc.dim)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)
