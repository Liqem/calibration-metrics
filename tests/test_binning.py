import numpy as np
import pytest

from calibration_metrics.binning import assign_bins, bin_edges


def test_uniform_edges_are_evenly_spaced():
    np.testing.assert_allclose(bin_edges([0.5], n_bins=5), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def test_bins_include_their_upper_edge_and_the_first_includes_zero():
    ids, _ = assign_bins([0.0, 0.1, 0.1000001, 0.95, 1.0], n_bins=10)

    assert ids.tolist() == [0, 0, 1, 9, 9]


def test_a_single_bin_holds_everything():
    ids, edges = assign_bins([0.0, 0.3, 1.0], n_bins=1)

    assert ids.tolist() == [0, 0, 0]
    assert edges.tolist() == [0.0, 1.0]


def test_quantile_bins_hold_equal_numbers_of_predictions():
    rng = np.random.default_rng(0)
    prob = rng.beta(2, 5, size=1000)

    ids, edges = assign_bins(prob, n_bins=4, strategy="quantile")

    assert np.bincount(ids).tolist() == [250, 250, 250, 250]
    assert edges[0] == 0.0
    assert edges[-1] == 1.0
    assert np.all(np.diff(edges) > 0)


def test_quantile_edges_follow_the_data():
    edges = bin_edges([0.1, 0.2, 0.3, 0.4, 0.5], n_bins=2, strategy="quantile")

    np.testing.assert_allclose(edges, [0.0, 0.3, 1.0])


def test_quantile_binning_reports_empty_bins_clearly():
    with pytest.raises(
        ValueError,
        match=r"Could not make 4 equal-frequency bins: bin\(s\) .* \(2 distinct among 6\)",
    ):
        assign_bins([0.2, 0.2, 0.2, 0.8, 0.8, 0.8], n_bins=4, strategy="quantile")


def test_quantile_binning_explains_ties_when_there_are_enough_distinct_values():
    prob = [0.0] * 95 + [0.1, 0.2, 0.3, 0.4, 0.5]

    with pytest.raises(ValueError, match=r"too many share one value \(6 distinct among 100\)"):
        assign_bins(prob, n_bins=3, strategy="quantile")


def test_quantile_binning_needs_at_least_as_many_predictions_as_bins():
    with pytest.raises(ValueError, match="Use fewer bins"):
        assign_bins([0.1, 0.2, 0.3], n_bins=5, strategy="quantile")


def test_uniform_bins_may_be_empty():
    ids, _ = assign_bins([0.05, 0.95], n_bins=10)

    assert ids.tolist() == [0, 9]
