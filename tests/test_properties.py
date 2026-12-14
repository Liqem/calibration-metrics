"""Property-based tests: rules that must hold for any valid input."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from calibration_metrics.metrics import (
    brier_decomposition,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
)
from calibration_metrics.reliability import reliability_diagram_data

probabilities = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
samples = st.lists(st.tuples(st.integers(0, 1), probabilities), min_size=1, max_size=200)
bin_counts = st.integers(min_value=1, max_value=20)


def split(pairs):
    y_true = [label for label, _ in pairs]
    y_prob = [prob for _, prob in pairs]
    return y_true, y_prob


def reference_ece(y_true, y_prob, n_bins):
    """A deliberately simple, loop based ECE written independently of the library."""
    total = 0.0
    for b in range(n_bins):
        lower, upper = b / n_bins, (b + 1) / n_bins
        members = [
            (t, p)
            for t, p in zip(y_true, y_prob, strict=True)
            if (lower < p <= upper) or (b == 0 and p == 0.0)
        ]
        if members:
            mean_prob = sum(p for _, p in members) / len(members)
            freq = sum(t for t, _ in members) / len(members)
            total += len(members) / len(y_true) * abs(freq - mean_prob)
    return total


@given(samples, bin_counts)
def test_ece_is_between_zero_and_mce_and_mce_is_at_most_one(pairs, n_bins):
    y_true, y_prob = split(pairs)

    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    mce = maximum_calibration_error(y_true, y_prob, n_bins=n_bins)

    assert 0.0 <= ece <= mce + 1e-12
    assert mce <= 1.0


@given(
    st.lists(st.tuples(st.integers(0, 1), st.integers(1, 999)), min_size=1, max_size=200),
    bin_counts,
)
def test_ece_matches_an_independent_reference_implementation(pairs, n_bins):
    # Probabilities on a 1/1000 grid with no value on a bin edge, so the two implementations
    # cannot disagree because of floating point rounding at an edge.
    y_true = [label for label, _ in pairs]
    y_prob = [(k + 0.5) / 1000 for _, k in pairs]

    expected = reference_ece(y_true, y_prob, n_bins)

    assert expected_calibration_error(y_true, y_prob, n_bins=n_bins) == pytest.approx(
        expected, abs=1e-12
    )


@given(samples, bin_counts)
def test_brier_decomposition_always_adds_up(pairs, n_bins):
    y_true, y_prob = split(pairs)

    parts = brier_decomposition(y_true, y_prob, n_bins=n_bins)

    total = (
        parts.reliability
        - parts.resolution
        + parts.uncertainty
        + parts.within_bin_variance
        - parts.within_bin_covariance
    )
    assert total == pytest.approx(parts.brier_score, abs=1e-12)
    assert parts.brier_score == pytest.approx(brier_score(y_true, y_prob), abs=1e-15)
    assert parts.reliability >= 0.0
    assert parts.resolution >= 0.0
    assert 0.0 <= parts.uncertainty <= 0.25


@settings(max_examples=25, deadline=None)
@given(st.integers(min_value=0, max_value=2**32 - 1))
def test_a_perfectly_calibrated_sample_has_ece_near_zero(seed):
    # Outcomes are drawn with exactly the predicted probability, so any ECE is sampling noise.
    rng = np.random.default_rng(seed)
    y_prob = rng.uniform(size=20_000)
    y_true = (rng.uniform(size=20_000) < y_prob).astype(int)

    assert expected_calibration_error(y_true, y_prob, n_bins=10) < 0.03
    assert expected_calibration_error(y_true, y_prob, n_bins=10, strategy="quantile") < 0.03


@settings(max_examples=25, deadline=None)
@given(st.integers(min_value=0, max_value=2**32 - 1))
def test_pushing_calibrated_predictions_towards_certainty_raises_ece(seed):
    rng = np.random.default_rng(seed)
    y_prob = rng.uniform(size=20_000)
    y_true = (rng.uniform(size=20_000) < y_prob).astype(int)
    # Stretching by 1.8 around 0.5 makes the gap about 0.44 * |p - 0.5|, roughly 0.11 on average.
    overconfident = np.clip(0.5 + 1.8 * (y_prob - 0.5), 0.0, 1.0)

    assert (
        expected_calibration_error(y_true, overconfident)
        > expected_calibration_error(y_true, y_prob) + 0.05
    )


@given(samples, bin_counts, st.randoms(use_true_random=False))
def test_the_order_of_samples_does_not_matter(pairs, n_bins, random):
    shuffled = list(pairs)
    random.shuffle(shuffled)

    original = expected_calibration_error(*split(pairs), n_bins=n_bins)
    reordered = expected_calibration_error(*split(shuffled), n_bins=n_bins)

    assert reordered == pytest.approx(original, abs=1e-12)


@given(samples, bin_counts)
def test_lists_and_arrays_give_identical_results(pairs, n_bins):
    y_true, y_prob = split(pairs)

    from_lists = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    from_arrays = expected_calibration_error(np.array(y_true), np.array(y_prob), n_bins=n_bins)

    assert from_lists == from_arrays


@given(samples, bin_counts)
def test_bin_counts_add_up_to_the_number_of_samples(pairs, n_bins):
    y_true, y_prob = split(pairs)

    data = reliability_diagram_data(y_true, y_prob, n_bins=n_bins)

    assert data.n_samples == len(pairs)
    assert len(data.count) == n_bins


@given(st.lists(st.integers(0, 1), min_size=1, max_size=200))
def test_always_predicting_the_base_rate_is_calibrated_with_one_bin(y_true):
    base_rate = float(np.mean(y_true))
    y_prob = [base_rate] * len(y_true)

    assert expected_calibration_error(y_true, y_prob, n_bins=1) == pytest.approx(0.0, abs=1e-12)
    assert brier_score(y_true, y_prob) == pytest.approx(base_rate * (1 - base_rate), abs=1e-12)
