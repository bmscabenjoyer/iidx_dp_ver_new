"""Shared retrieval ranking metrics with consistent average tie handling."""

from __future__ import annotations

import numpy as np


def best_positive_rank(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
) -> float:
    """Return the 1-indexed rank of the best positive among negatives.

    Negatives exactly tied with the best positive score count as half a rank
    ahead, giving the average rank over ties. Returns NaN when either mask is
    empty; positive and negative masks must be disjoint.
    """
    scores_f32 = np.asarray(scores, dtype=np.float32).reshape(-1)
    positive_bool = np.asarray(positive, dtype=bool).reshape(-1)
    negative_bool = np.asarray(negative, dtype=bool).reshape(-1)
    if (
        scores_f32.shape != positive_bool.shape
        or scores_f32.shape != negative_bool.shape
    ):
        raise ValueError("scores, positive, and negative must have matching lengths")
    if np.any(positive_bool & negative_bool):
        raise ValueError("Positive and negative masks must be disjoint")
    if not np.any(positive_bool) or not np.any(negative_bool):
        return float("nan")
    best_pos = float(np.max(scores_f32[positive_bool]))
    neg_scores = scores_f32[negative_bool]
    n_gt = int(np.sum(neg_scores > best_pos))
    n_eq = int(np.sum(neg_scores == best_pos))
    return float(1.0 + n_gt + 0.5 * n_eq)
