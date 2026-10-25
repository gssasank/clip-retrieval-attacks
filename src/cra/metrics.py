"""Retrieval metrics and bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import torch


def ranks(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """0-based rank of `target[i]` among the candidates in `scores[i]`.

    Ties count against the target: a model that gives every candidate the same score
    ranks the target last, not first, so a defense cannot win by collapsing embeddings.
    """
    target_scores = scores.gather(1, target.view(-1, 1))
    return (scores >= target_scores).sum(dim=1) - 1


def recall_at_k(rank_values: np.ndarray, ks: Iterable[int] = (1, 5, 10)) -> dict[int, float]:
    rank_values = np.asarray(rank_values)
    return {k: float((rank_values < k).mean()) for k in ks}


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval over queries."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    stats = np.array([statistic(values[row]) for row in idx])
    tail = (1 - confidence) / 2
    return float(np.quantile(stats, tail)), float(np.quantile(stats, 1 - tail))
