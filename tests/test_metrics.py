import numpy as np
import torch

from cra.metrics import bootstrap_ci, ranks, recall_at_k


def test_ranks_basic():
    scores = torch.tensor([[0.9, 0.1, 0.5], [0.2, 0.8, 0.3]])
    assert ranks(scores, torch.tensor([0, 0])).tolist() == [0, 2]


def test_ties_count_against_target():
    scores = torch.full((1, 1000), 0.5)
    assert ranks(scores, torch.tensor([0])).item() == 999


def test_recall_at_k():
    assert recall_at_k(np.array([0, 3, 9, 50]), ks=(1, 5, 10)) == {1: 0.25, 5: 0.5, 10: 0.75}


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    values = np.random.default_rng(0).random(500) < 0.3
    lo, hi = bootstrap_ci(values.astype(float), seed=1)
    assert lo < values.mean() < hi
    assert (lo, hi) == bootstrap_ci(values.astype(float), seed=1)
