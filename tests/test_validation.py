import numpy as np
import pytest

from calibration_metrics._validation import (
    check_inputs,
    check_n_bins,
    check_probabilities,
    check_strategy,
)


def test_lists_and_arrays_are_accepted_and_returned_as_floats():
    true, prob = check_inputs([0, 1, 1], np.array([0.2, 0.5, 1.0]))

    assert true.dtype == np.float64
    assert prob.dtype == np.float64
    assert true.tolist() == [0.0, 1.0, 1.0]


def test_boolean_labels_are_accepted():
    true, _ = check_inputs([True, False], [0.9, 0.1])

    assert true.tolist() == [1.0, 0.0]


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="same length, got 2 labels and 3 probabilities"):
        check_inputs([0, 1], [0.1, 0.2, 0.3])


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        check_inputs([], [])


@pytest.mark.parametrize("bad", [[[0.1], [0.2]], np.zeros((2, 2))])
def test_two_dimensional_probabilities_are_rejected_with_a_hint(bad):
    with pytest.raises(ValueError, match=r"one-dimensional, got an array with shape .*ravel\(\)"):
        check_inputs([0, 1], bad)


def test_a_single_number_is_rejected():
    with pytest.raises(ValueError, match="got a single value"):
        check_probabilities(0.5)


def test_ragged_input_is_rejected():
    with pytest.raises(ValueError, match="flat sequence of numbers"):
        check_probabilities([0.1, [0.2, 0.3]])


@pytest.mark.parametrize("bad", [["a", "b"], [1 + 2j, 0.5]])
def test_non_numeric_input_is_rejected(bad):
    with pytest.raises(TypeError, match="must contain real numbers"):
        check_probabilities(bad)


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_probabilities_outside_zero_to_one_are_rejected(value):
    with pytest.raises(ValueError, match=rf"between 0 and 1, but 1 value\(s\) .*{value:g}"):
        check_inputs([0, 1], [0.5, value])


def test_the_error_shows_at_most_three_examples():
    with pytest.raises(
        ValueError, match=r"5 value\(s\) are outside that range \(for example 2, 3, 4\)"
    ):
        check_probabilities([2, 3, 4, 5, 6])


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_probabilities_are_rejected(value):
    with pytest.raises(ValueError, match="NaN or infinite"):
        check_inputs([0, 1], [0.5, value])


def test_labels_other_than_zero_and_one_are_rejected():
    with pytest.raises(ValueError, match=r"only 0 and 1 .* also contains 0.5, 2"):
        check_inputs([0, 2, 0.5, 2], [0.1, 0.2, 0.3, 0.4])


def test_zero_and_one_are_valid_probabilities():
    _, prob = check_inputs([0, 1], [0, 1])

    assert prob.tolist() == [0.0, 1.0]


@pytest.mark.parametrize("n_bins", [1, 10, np.int64(5)])
def test_valid_bin_counts(n_bins):
    assert check_n_bins(n_bins) == int(n_bins)


@pytest.mark.parametrize("n_bins", [0, -3])
def test_bin_count_must_be_positive(n_bins):
    with pytest.raises(ValueError, match="at least 1"):
        check_n_bins(n_bins)


@pytest.mark.parametrize("n_bins", [2.5, "10", True])
def test_bin_count_must_be_a_whole_number(n_bins):
    with pytest.raises(TypeError, match="whole number"):
        check_n_bins(n_bins)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="one of 'uniform', 'quantile', got 'equal'"):
        check_strategy("equal")


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_known_strategies(strategy):
    assert check_strategy(strategy) == strategy
