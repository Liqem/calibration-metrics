import math

import numpy as np

from calibration_metrics.reliability import reliability_diagram_data


def test_hand_worked_example():
    # Bin [0, 0.5]: predictions 0.1, 0.4, 0.35 (mean 0.2833), outcomes 0, 0, 1 (frequency 1/3).
    # Bin (0.5, 1]: prediction 0.8, outcome 1.
    data = reliability_diagram_data([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], n_bins=2)

    assert data.bin_lower.tolist() == [0.0, 0.5]
    assert data.bin_upper.tolist() == [0.5, 1.0]
    np.testing.assert_allclose(data.mean_predicted, [0.85 / 3, 0.8])
    np.testing.assert_allclose(data.observed_frequency, [1 / 3, 1.0])
    assert data.count.tolist() == [3, 1]
    np.testing.assert_allclose(data.gap, [0.05, 0.2])
    assert data.n_samples == 4


def test_empty_bins_have_nan_statistics_and_zero_count():
    data = reliability_diagram_data([0, 1], [0.05, 0.95], n_bins=10)

    assert data.count.tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert np.isnan(data.mean_predicted[1:9]).all()
    assert np.isnan(data.observed_frequency[1:9]).all()


def test_rows_use_none_for_empty_bins():
    rows = reliability_diagram_data([1], [0.9], n_bins=2).to_rows()

    assert rows == [
        {
            "bin_lower": 0.0,
            "bin_upper": 0.5,
            "mean_predicted": None,
            "observed_frequency": None,
            "count": 0,
        },
        {
            "bin_lower": 0.5,
            "bin_upper": 1.0,
            "mean_predicted": 0.9,
            "observed_frequency": 1.0,
            "count": 1,
        },
    ]
    assert not any(isinstance(v, float) and math.isnan(v) for row in rows for v in row.values())


def test_quantile_strategy_is_supported():
    data = reliability_diagram_data(
        [0, 1, 0, 1], [0.1, 0.2, 0.7, 0.9], n_bins=2, strategy="quantile"
    )

    assert data.count.tolist() == [2, 2]
    np.testing.assert_allclose(data.observed_frequency, [0.5, 0.5])
