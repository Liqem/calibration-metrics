"""Calibration error and Brier score metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from calibration_metrics._validation import Strategy, check_inputs
from calibration_metrics.binning import assign_bins
from calibration_metrics.reliability import reliability_diagram_data


def expected_calibration_error(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
) -> float:
    """Expected Calibration Error (ECE): the average gap between confidence and reality.

    Predictions are grouped into bins. In each bin the gap is the absolute difference between the
    fraction of outcomes that were 1 and the average predicted probability. ECE is the average of
    those gaps, weighted by how many predictions fall in each bin. 0 means perfectly calibrated;
    the worst possible value is 1.

    Args:
        y_true: Observed outcomes, 0 or 1.
        y_prob: Predicted probability that each outcome is 1.
        n_bins: Number of bins. More bins show more detail but each estimate is noisier.
        strategy: ``"uniform"`` (equal-width bins) or ``"quantile"`` (equal-frequency bins).

    Returns:
        The ECE, between 0 and 1.

    Example:
        >>> round(expected_calibration_error([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], n_bins=2), 4)
        0.0875
    """
    data = reliability_diagram_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    nonempty = data.count > 0
    weights = data.count[nonempty] / data.n_samples
    return float(np.sum(weights * data.gap[nonempty]))


def maximum_calibration_error(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
) -> float:
    """Maximum Calibration Error (MCE): the largest gap in any non-empty bin.

    Useful when the worst case matters more than the average, for example when a decision is
    taken whenever the model is very confident. It is never smaller than the ECE.

    Args:
        y_true: Observed outcomes, 0 or 1.
        y_prob: Predicted probability that each outcome is 1.
        n_bins: Number of bins.
        strategy: ``"uniform"`` (equal-width bins) or ``"quantile"`` (equal-frequency bins).

    Returns:
        The MCE, between 0 and 1.

    Example:
        >>> round(maximum_calibration_error([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], n_bins=2), 4)
        0.2
    """
    data = reliability_diagram_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    return float(np.max(data.gap[data.count > 0]))


def brier_score(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Brier score: the mean squared difference between predicted probability and outcome.

    Lower is better. 0 is a perfect forecast; always predicting 0.5 scores 0.25. Unlike ECE it
    needs no bins, and it rewards both calibration and the ability to tell outcomes apart.

    Args:
        y_true: Observed outcomes, 0 or 1.
        y_prob: Predicted probability that each outcome is 1.

    Returns:
        The Brier score, between 0 and 1.

    Example:
        >>> round(brier_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 6)
        0.158125
    """
    true, prob = check_inputs(y_true, y_prob)
    return float(np.mean((prob - true) ** 2))


@dataclass(frozen=True)
class BrierDecomposition:
    """The Brier score split into the parts that explain it.

    The parts always add up exactly::

        brier_score == reliability - resolution + uncertainty
                       + within_bin_variance - within_bin_covariance

    When every prediction in a bin has the same value (as with a model that only outputs a few
    distinct probabilities), the last two terms are 0 and this is Murphy's classic three-part
    decomposition.

    Attributes:
        brier_score: The Brier score itself.
        reliability: Calibration error part. Lower is better; 0 means each bin's average
            prediction equals its observed frequency.
        resolution: How far the bins' observed frequencies are from the overall base rate.
            Higher is better; it measures how well the model separates outcomes.
        uncertainty: ``base_rate * (1 - base_rate)``. A property of the data, not the model.
        within_bin_variance: Spread of predictions inside their bins.
        within_bin_covariance: Twice the covariance of predictions and outcomes inside bins.
    """

    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin_variance: float
    within_bin_covariance: float


def brier_decomposition(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
) -> BrierDecomposition:
    """Split the Brier score into reliability, resolution and uncertainty.

    Uses Murphy's (1973) decomposition over binned predictions, plus the two within-bin terms of
    Stephenson, Coelho and Doblas-Reyes (2008) so the parts add up to the exact Brier score.

    Args:
        y_true: Observed outcomes, 0 or 1.
        y_prob: Predicted probability that each outcome is 1.
        n_bins: Number of bins.
        strategy: ``"uniform"`` (equal-width bins) or ``"quantile"`` (equal-frequency bins).

    Returns:
        The Brier score and its parts.

    Example:
        >>> parts = brier_decomposition([0, 1, 0, 1], [0.2, 0.2, 0.7, 0.7], n_bins=10)
        >>> round(parts.reliability, 4), round(parts.resolution, 4), parts.uncertainty
        (0.065, 0.0, 0.25)
    """
    true, prob = check_inputs(y_true, y_prob)
    bin_ids, _ = assign_bins(prob, n_bins, strategy)
    data = reliability_diagram_data(true, prob, n_bins=n_bins, strategy=strategy)
    n = prob.size
    nonempty = data.count > 0
    counts = data.count[nonempty]
    bin_mean = data.mean_predicted[nonempty]
    bin_freq = data.observed_frequency[nonempty]
    base_rate = float(np.mean(true))

    # Each sample's own bin average, for the within-bin terms.
    sample_mean = data.mean_predicted[bin_ids]
    sample_freq = data.observed_frequency[bin_ids]

    return BrierDecomposition(
        brier_score=float(np.mean((prob - true) ** 2)),
        reliability=float(np.sum(counts * (bin_mean - bin_freq) ** 2) / n),
        resolution=float(np.sum(counts * (bin_freq - base_rate) ** 2) / n),
        uncertainty=base_rate * (1.0 - base_rate),
        within_bin_variance=float(np.mean((prob - sample_mean) ** 2)),
        within_bin_covariance=float(2.0 * np.mean((prob - sample_mean) * (true - sample_freq))),
    )
