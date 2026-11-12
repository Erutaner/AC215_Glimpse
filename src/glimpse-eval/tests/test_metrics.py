import numpy as np
import pytest

from glimpse_eval import metrics


def unit(*rows):
    x = np.array(rows, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_perfect_retrieval_has_rank_one():
    img = np.eye(3, dtype=np.float32)
    txt = np.repeat(np.eye(3, dtype=np.float32), 2, axis=0)  # two captions per image
    cap_img = np.array([0, 0, 1, 1, 2, 2])
    assert metrics.t2i_ranks(txt, img, cap_img).tolist() == [1] * 6
    assert metrics.i2t_ranks(txt, img, cap_img).tolist() == [1, 1, 1]
    s = metrics.summarize(metrics.t2i_ranks(txt, img, cap_img))
    assert s["R@1"] == 1.0 and s["MRR"] == 1.0 and s["medR"] == 1.0


def test_t2i_rank_counts_images_scored_higher():
    img = unit([1, 0, 0], [0, 1, 0], [0, 0, 1])
    # caption belongs to image 2 but is closest to 0, then 1, then 2
    txt = unit([0.9, 0.4, 0.1])
    assert metrics.t2i_ranks(txt, img, np.array([2])).tolist() == [3]


def test_i2t_uses_best_positive_and_ignores_other_positives():
    img = unit([1, 0], [0, 1])
    # image 0 has two captions: one poor (rank would be 2), one good
    txt = unit([0.2, 1.0],   # caption 0 -> image 0 (poor match)
               [1.0, 0.05],  # caption 1 -> image 0 (good match)
               [0.0, 1.0])   # caption 2 -> image 1
    cap_img = np.array([0, 0, 1])
    # image 0: best positive is caption 1, nothing wrong scores higher -> rank 1
    # image 1: its caption scores 1.0, the wrong captions score lower -> rank 1
    assert metrics.i2t_ranks(txt, img, cap_img).tolist() == [1, 1]
    # t2i: caption 0 prefers image 1 -> rank 2
    assert metrics.t2i_ranks(txt, img, cap_img).tolist() == [2, 1, 1]


def test_chunking_does_not_change_results():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(40, 8)).astype(np.float32)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    cap_img = np.repeat(np.arange(40), 5)
    txt = img[cap_img] + 0.8 * rng.normal(size=(200, 8)).astype(np.float32)
    txt /= np.linalg.norm(txt, axis=1, keepdims=True)
    a = metrics.t2i_ranks(txt, img, cap_img, chunk=7)
    b = metrics.t2i_ranks(txt, img, cap_img, chunk=10_000)
    c = metrics.i2t_ranks(txt, img, cap_img, chunk=3)
    d = metrics.i2t_ranks(txt, img, cap_img, chunk=10_000)
    assert np.array_equal(a, b) and np.array_equal(c, d)


def test_metric_values_from_ranks():
    ranks = np.array([1, 2, 5, 11])
    s = metrics.summarize(ranks)
    assert s["R@1"] == 0.25
    assert s["R@5"] == 0.75
    assert s["R@10"] == 0.75
    assert s["MRR"] == pytest.approx((1 + 0.5 + 0.2 + 1 / 11) / 4)


def test_bad_inputs_are_rejected():
    img = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError):
        metrics.t2i_ranks(np.eye(3, dtype=np.float32), img, np.array([0, 1, 1]))  # dim mismatch
    with pytest.raises(ValueError):
        metrics.t2i_ranks(img, img, np.array([0, 5]))  # index out of range
    with pytest.raises(ValueError):
        metrics.i2t_ranks(img[:1], img, np.array([0]))  # image 1 has no caption
