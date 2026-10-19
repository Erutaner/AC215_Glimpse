"""Cheap image-quality signals and a screenshot heuristic, all numpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class QualitySignals:
    sharpness: float        # variance of the Laplacian on a 800px grey image
    brightness: float       # mean luma, 0..1
    clipped_frac: float     # share of pixels that are blown out or crushed
    flat_frac: float        # share of pixels in the 3 most common colours (screenshots are flat)
    unique_colors: int      # distinct colours after quantisation


def _grey(img: Image.Image, side: int = 800) -> np.ndarray:
    g = img.convert("L")
    g.thumbnail((side, side))
    return np.asarray(g, dtype=np.float32)


def measure(img: Image.Image) -> QualitySignals:
    g = _grey(img)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    sharpness = float(lap.var())
    brightness = float(g.mean() / 255.0)
    clipped = float(((g <= 8) | (g >= 247)).mean())

    small = img.convert("RGB")
    small.thumbnail((160, 160))
    q = (np.asarray(small, dtype=np.uint8) >> 3).reshape(-1, 3)      # 32 levels per channel
    keys = q[:, 0].astype(np.int32) * 1024 + q[:, 1].astype(np.int32) * 32 + q[:, 2]
    _, counts = np.unique(keys, return_counts=True)
    counts.sort()
    flat = float(counts[-3:].sum() / counts.sum()) if counts.size else 0.0
    return QualitySignals(sharpness, brightness, clipped, flat, int(counts.size))


def looks_like_screenshot(sig: QualitySignals, width: int, height: int, has_camera_exif: bool,
                          clip_screenshot_prob: float | None = None) -> bool:
    """Screenshots: no camera EXIF, phone aspect ratio, large flat-colour areas."""
    if has_camera_exif:
        return False
    ratio = max(width, height) / max(1, min(width, height))
    phone_like = 1.7 <= ratio <= 2.3
    if sig.flat_frac >= 0.45:
        return True
    if phone_like and sig.flat_frac >= 0.25:
        return True
    if clip_screenshot_prob is not None and clip_screenshot_prob >= 0.5 and sig.flat_frac >= 0.15:
        return True
    return False


def combined_quality(sig: QualitySignals, aesthetic: float | None) -> float:
    """0..1, used to pick the best photo of a near-duplicate group."""
    sharp = min(1.0, np.log1p(max(sig.sharpness, 0.0)) / np.log1p(2000.0))
    exposure = 1.0 - min(1.0, abs(sig.brightness - 0.5) / 0.5) * 0.6 - min(1.0, sig.clipped_frac * 2.5)
    exposure = max(0.0, exposure)
    if aesthetic is None:
        aes = 0.5
    else:
        aes = min(1.0, max(0.0, (aesthetic - 3.5) / 3.0))
    return float(round(0.40 * sharp + 0.25 * exposure + 0.35 * aes, 4))
