"""Per-bin summary of predictions and outcomes: the data behind a reliability diagram."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from calibration_metrics._validation import Strategy, check_inputs
from calibration_metrics.binning import assign_bins


@dataclass(frozen=True, eq=False)
class ReliabilityDiagram:
    """Per-bin statistics for a reliability diagram.

    Each attribute is an array with one entry per bin. For a well calibrated model,
    ``observed_frequency`` is close to ``mean_predicted`` in every bin.

    Attributes:
        bin_lower: Lower edge of each bin.
        bin_upper: Upper edge of each bin.
        mean_predicted: Average predicted probability in the bin (NaN if the bin is empty).
        observed_frequency: Fraction of outcomes in the bin that were 1 (NaN if the bin is empty).
        count: Number of predictions in the bin.
    """

    bin_lower: NDArray[np.float64]
    bin_upper: NDArray[np.float64]
    mean_predicted: NDArray[np.float64]
    observed_frequency: NDArray[np.float64]
    count: NDArray[np.int64]

    @property
    def n_samples(self) -> int:
        """Total number of predictions across all bins."""
        return int(self.count.sum())

    @property
    def gap(self) -> NDArray[np.float64]:
        """Absolute difference between observed frequency and mean prediction (NaN if empty)."""
        return np.abs(self.observed_frequency - self.mean_predicted)

    def to_rows(self) -> list[dict[str, float | int | None]]:
        """Return one dictionary per bin, convenient for printing or building a DataFrame.

        Empty bins have ``None`` instead of NaN for their mean prediction and observed frequency.
        """
        rows: list[dict[str, float | int | None]] = []
        for lower, upper, mean, freq, count in zip(
            self.bin_lower,
            self.bin_upper,
            self.mean_predicted,
            self.observed_frequency,
            self.count,
            strict=True,
        ):
            rows.append(
                {
                    "bin_lower": float(lower),
                    "bin_upper": float(upper),
                    "mean_predicted": None if count == 0 else float(mean),
                    "observed_frequency": None if count == 0 else float(freq),
                    "count": int(count),
                }
            )
        return rows


def reliability_diagram_data(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
) -> ReliabilityDiagram:
    """Group predictions into bins and summarise each bin.

    Args:
        y_true: Observed outcomes, 0 or 1.
        y_prob: Predicted probability that each outcome is 1.
        n_bins: Number of bins.
        strategy: ``"uniform"`` (equal-width bins, which may be empty) or ``"quantile"``
            (equal-frequency bins, never empty).

    Returns:
        The per-bin mean prediction, observed frequency and count.

    Example:
        >>> data = reliability_diagram_data([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], n_bins=2)
        >>> data.count.tolist(), data.observed_frequency.round(3).tolist()
        ([3, 1], [0.333, 1.0])
    """
    true, prob = check_inputs(y_true, y_prob)
    bin_ids, edges = assign_bins(prob, n_bins, strategy)
    n = len(edges) - 1

    count = np.bincount(bin_ids, minlength=n).astype(np.int64)
    prob_sum = np.bincount(bin_ids, weights=prob, minlength=n)
    true_sum = np.bincount(bin_ids, weights=true, minlength=n)
    nonempty = count > 0
    mean_predicted = np.divide(prob_sum, count, out=np.full(n, np.nan), where=nonempty)
    observed_frequency = np.divide(true_sum, count, out=np.full(n, np.nan), where=nonempty)

    return ReliabilityDiagram(
        bin_lower=edges[:-1].copy(),
        bin_upper=edges[1:].copy(),
        mean_predicted=mean_predicted,
        observed_frequency=observed_frequency,
        count=count,
    )
