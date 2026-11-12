import numpy as np

from glimpse_eval import stats


def test_ci_contains_mean_and_narrows_with_more_data():
    rng = np.random.default_rng(1)
    small = rng.binomial(1, 0.6, size=200).astype(float)
    large = rng.binomial(1, 0.6, size=5000).astype(float)
    a = stats.bootstrap_ci(small, n_boot=2000, seed=0)
    b = stats.bootstrap_ci(large, n_boot=2000, seed=0)
    assert a.low <= a.value <= a.high
    assert (b.high - b.low) < (a.high - a.low)
    assert b.low < 0.6 < b.high


def test_cluster_bootstrap_is_wider_when_captions_share_an_image():
    # 300 images x 5 captions; whether a caption is found depends on its image
    rng = np.random.default_rng(2)
    image_ok = rng.binomial(1, 0.5, size=300)
    values = np.repeat(image_ok, 5).astype(float)
    groups = np.repeat(np.arange(300), 5)
    naive = stats.bootstrap_ci(values, None, n_boot=2000, seed=0)
    cluster = stats.bootstrap_ci(values, groups, n_boot=2000, seed=0)
    assert naive.value == cluster.value
    assert (cluster.high - cluster.low) > 1.8 * (naive.high - naive.low)  # ~sqrt(5) wider


def test_paired_test_detects_a_real_difference():
    rng = np.random.default_rng(3)
    base = rng.binomial(1, 0.5, size=2000).astype(float)
    better = base.copy()
    flip = (base == 0) & (rng.random(2000) < 0.15)  # fixes ~7.5% of queries
    better[flip] = 1
    res = stats.paired_bootstrap(better, base, n_boot=5000, seed=0)
    assert res["diff"] > 0 and res["ci"][0] > 0
    assert res["p_value"] < 0.01 and res["significant"]


def test_paired_test_on_identical_models_is_not_significant():
    x = np.random.default_rng(4).binomial(1, 0.5, size=500).astype(float)
    res = stats.paired_bootstrap(x, x.copy(), n_boot=2000, seed=0)
    assert res["diff"] == 0 and res["p_value"] == 1.0 and not res["significant"]


def test_paired_test_noise_only_gives_large_p():
    rng = np.random.default_rng(5)
    a = rng.binomial(1, 0.5, size=1000).astype(float)
    b = rng.binomial(1, 0.5, size=1000).astype(float)
    b[:] = np.where(rng.random(1000) < 0.5, a, b)  # correlated, same expected score
    res = stats.paired_bootstrap(a, b, n_boot=4000, seed=0)
    assert res["ci"][0] < 0 < res["ci"][1] or abs(res["diff"]) < 0.05
