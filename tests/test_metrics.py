"""Hand-worked examples and cross-checks against scikit-learn."""

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from calibration_metrics.metrics import (
    brier_decomposition,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
)
from calibration_metrics.reliability import reliability_diagram_data

Y_TRUE = [0, 0, 1, 1]
Y_PROB = [0.1, 0.4, 0.35, 0.8]


def test_ece_hand_worked():
    # Bin [0, 0.5]: mean prediction 0.85 / 3 = 0.28333, frequency 1/3, gap 0.05, weight 3/4.
    # Bin (0.5, 1]: mean prediction 0.8, frequency 1, gap 0.2, weight 1/4.
    # ECE = 0.75 * 0.05 + 0.25 * 0.2 = 0.0875
    assert expected_calibration_error(Y_TRUE, Y_PROB, n_bins=2) == pytest.approx(0.0875)


def test_mce_hand_worked():
    assert maximum_calibration_error(Y_TRUE, Y_PROB, n_bins=2) == pytest.approx(0.2)


def test_brier_hand_worked():
    # (0.1^2 + 0.4^2 + 0.65^2 + 0.2^2) / 4 = (0.01 + 0.16 + 0.4225 + 0.04) / 4
    assert brier_score(Y_TRUE, Y_PROB) == pytest.approx(0.158125)


def test_a_perfectly_calibrated_discrete_forecaster_has_zero_ece():
    # Says 0.25 four times (one comes true) and 0.75 four times (three come true).
    y_true = [1, 0, 0, 0, 1, 1, 1, 0]
    y_prob = [0.25] * 4 + [0.75] * 4

    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0, abs=1e-15)
    assert maximum_calibration_error(y_true, y_prob) == pytest.approx(0.0, abs=1e-15)


def test_a_confident_wrong_forecaster_has_maximum_error():
    assert expected_calibration_error([0, 0, 1], [1.0, 1.0, 0.0]) == pytest.approx(1.0)
    assert brier_score([0, 0, 1], [1.0, 1.0, 0.0]) == pytest.approx(1.0)


def test_brier_decomposition_hand_worked():
    # 0.2 predicted five times (1 of 5 true), 0.7 predicted five times (4 of 5 true).
    # Reliability = (5 * 0^2 + 5 * 0.1^2) / 10 = 0.005
    # Resolution  = (5 * 0.3^2 + 5 * 0.3^2) / 10 = 0.09, base rate 0.5
    # Uncertainty = 0.5 * 0.5 = 0.25
    # Brier       = 0.25 - 0.09 + 0.005 = 0.165
    y_true = [1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
    y_prob = [0.2] * 5 + [0.7] * 5

    parts = brier_decomposition(y_true, y_prob)

    assert parts.reliability == pytest.approx(0.005)
    assert parts.resolution == pytest.approx(0.09)
    assert parts.uncertainty == pytest.approx(0.25)
    assert parts.within_bin_variance == pytest.approx(0.0)
    assert parts.within_bin_covariance == pytest.approx(0.0)
    assert parts.brier_score == pytest.approx(0.165)
    assert parts.brier_score == pytest.approx(brier_score(y_true, y_prob))


def test_brier_decomposition_with_spread_inside_bins_still_adds_up():
    parts = brier_decomposition(Y_TRUE, Y_PROB, n_bins=2)

    total = (
        parts.reliability
        - parts.resolution
        + parts.uncertainty
        + parts.within_bin_variance
        - parts.within_bin_covariance
    )
    assert parts.within_bin_variance > 0
    assert total == pytest.approx(parts.brier_score)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("n_bins", [5, 10, 15])
def test_bins_match_scikit_learn_calibration_curve(strategy, n_bins):
    rng = np.random.default_rng(n_bins)
    y_prob = rng.uniform(size=2000)
    y_true = (rng.uniform(size=2000) < y_prob**1.5).astype(int)

    expected_freq, expected_mean = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )
    data = reliability_diagram_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    nonempty = data.count > 0

    np.testing.assert_allclose(data.observed_frequency[nonempty], expected_freq)
    np.testing.assert_allclose(data.mean_predicted[nonempty], expected_mean)


def test_brier_matches_scikit_learn():
    rng = np.random.default_rng(1)
    y_prob = rng.uniform(size=500)
    y_true = rng.integers(0, 2, size=500)

    assert brier_score(y_true, y_prob) == pytest.approx(brier_score_loss(y_true, y_prob))


def test_metrics_validate_their_inputs():
    with pytest.raises(ValueError, match="between 0 and 1"):
        expected_calibration_error([0, 1], [0.5, 1.2])
    with pytest.raises(ValueError, match="same length"):
        brier_score([0, 1, 1], [0.5, 0.5])
    with pytest.raises(ValueError, match="strategy"):
        maximum_calibration_error([0, 1], [0.5, 0.5], strategy="nope")  # type: ignore[arg-type]
