"""Grouping predictions into bins, the first step of every binned calibration metric."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from calibration_metrics._validation import (
    Strategy,
    check_n_bins,
    check_probabilities,
    check_strategy,
)


def bin_edges(
    y_prob: ArrayLike, n_bins: int = 10, strategy: Strategy = "uniform"
) -> NDArray[np.float64]:
    """Compute the ``n_bins + 1`` edges that split the range 0 to 1 into bins.

    Args:
        y_prob: Predicted probabilities. Only used by the ``"quantile"`` strategy.
        n_bins: Number of bins.
        strategy: ``"uniform"`` gives bins of equal width. ``"quantile"`` places the edges at
            quantiles of ``y_prob`` so each bin holds roughly the same number of predictions.

    Returns:
        Increasing edges, always starting at 0 and ending at 1.

    Example:
        >>> bin_edges([0.2, 0.9], n_bins=4)
        array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    n_bins = check_n_bins(n_bins)
    strategy = check_strategy(strategy)
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    prob = check_probabilities(y_prob)
    edges = np.quantile(prob, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    return np.asarray(edges, dtype=np.float64)


def assign_bins(
    y_prob: ArrayLike, n_bins: int = 10, strategy: Strategy = "uniform"
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Work out which bin each prediction falls into.

    Bins include their upper edge, and the first bin also includes 0, so with 10 uniform bins
    a prediction of exactly 0.1 is in the first bin and 1.0 is in the last. This matches
    ``sklearn.calibration.calibration_curve``.

    Args:
        y_prob: Predicted probabilities.
        n_bins: Number of bins.
        strategy: ``"uniform"`` (equal width) or ``"quantile"`` (equal frequency).

    Returns:
        A pair ``(bin_ids, edges)``: the bin index (0 to ``n_bins - 1``) of every prediction and
        the bin edges.

    Raises:
        ValueError: If ``strategy="quantile"`` cannot make ``n_bins`` non-empty bins, which happens
            when there are too few distinct predictions or too many share one value.

    Example:
        >>> ids, edges = assign_bins([0.05, 0.1, 0.55, 1.0], n_bins=2)
        >>> ids.tolist()
        [0, 0, 1, 1]
    """
    prob = check_probabilities(y_prob)
    edges = bin_edges(prob, n_bins, strategy)
    bin_ids = np.searchsorted(edges[1:-1], prob, side="left")
    if strategy == "quantile":
        counts = np.bincount(bin_ids, minlength=len(edges) - 1)
        empty = np.flatnonzero(counts == 0)
        if empty.size:
            msg = (
                f"Could not make {len(edges) - 1} equal-frequency bins: bin(s) "
                f"{', '.join(map(str, empty.tolist()))} would be empty because there are too few "
                "distinct predictions or too many share one value "
                f"({np.unique(prob).size} distinct among {prob.size}). "
                "Use fewer bins or strategy='uniform'."
            )
            raise ValueError(msg)
    return bin_ids, edges
