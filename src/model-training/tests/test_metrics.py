import numpy as np

from app.benchmark import recall_at_k


def test_recall_at_k_counts_hits_within_top_k():
    sims = np.array([[0.9, 0.1, 0.0], [0.2, 0.3, 0.9], [0.5, 0.4, 0.45]])
    truth = [[0], [0], [1]]          # q0 correct at rank 1, q1 at rank 3, q2 at rank 3
    r = recall_at_k(sims, truth, ks=(1, 2, 3))
    assert r == {"R@1": 33.33, "R@2": 33.33, "R@3": 100.0}


def test_recall_handles_multiple_relevant_items():
    sims = np.array([[0.1, 0.9, 0.8]])
    assert recall_at_k(sims, [[0, 2]], ks=(1, 2))["R@2"] == 100.0
