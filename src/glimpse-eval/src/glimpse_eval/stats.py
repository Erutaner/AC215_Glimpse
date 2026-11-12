"""Uncertainty for retrieval metrics.

Captions of the same image are not independent queries: if a model cannot
handle an image, all five of its captions fail together. Resampling captions
one by one would make confidence intervals too narrow. We therefore use a
cluster bootstrap: resample *images* with replacement and keep all of each
image's captions. For image-to-text every query is its own cluster.

`paired_bootstrap` compares two models on the same queries. Resampling the
same clusters for both models removes the variation that comes from which
images happen to be in the test set, so small but real differences show up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Interval:
    value: float
    low: float
    high: float

    def as_dict(self) -> dict:
        return {"value": self.value, "ci": [self.low, self.high]}


def _cluster_sums(values: np.ndarray, groups: np.ndarray | None):
    values = np.asarray(values, dtype=np.float64)
    if groups is None:
        return values, np.ones_like(values)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(np.float64)
    return sums, counts


def _boot_means(sums: np.ndarray, counts: np.ndarray, n_boot: int, seed: int,
                block: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = len(sums)
    out = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, block):
        e = min(s + block, n_boot)
        idx = rng.integers(0, g, size=(e - s, g), dtype=np.int64)
        out[s:e] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return out


def bootstrap_ci(values: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> Interval:
    """Percentile confidence interval for the mean of per-query values."""
    sums, counts = _cluster_sums(values, groups)
    point = float(sums.sum() / counts.sum())
    if n_boot <= 0:
        return Interval(point, float("nan"), float("nan"))
    boots = _boot_means(sums, counts, n_boot, seed)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(lo), float(hi))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, groups: np.ndarray | None = None,
                     n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Test whether metric(a) differs from metric(b) on the same queries.

    Returns the observed difference a - b, its confidence interval, and a
    two-sided p-value: twice the share of bootstrap differences on the other
    side of zero (with +1 smoothing so p is never exactly 0).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired test needs the same queries for both models")
    sums, counts = _cluster_sums(a - b, groups)
    diff = float(sums.sum() / counts.sum())
    boots = _boot_means(sums, counts, n_boot, seed)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    below = (np.sum(boots <= 0) + 1) / (n_boot + 1)
    above = (np.sum(boots >= 0) + 1) / (n_boot + 1)
    p = float(min(1.0, 2 * min(below, above)))
    return {"diff": diff, "ci": [float(lo), float(hi)], "p_value": p,
            "n_boot": n_boot, "significant": bool(p < alpha)}
