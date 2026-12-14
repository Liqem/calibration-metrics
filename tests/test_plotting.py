import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

from calibration_metrics.plotting import plot_reliability_diagram

Y_TRUE = [0, 0, 1, 1, 1, 0]
Y_PROB = [0.1, 0.4, 0.35, 0.8, 0.9, 0.7]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_draws_the_diagonal_the_model_curve_and_the_histogram():
    ax = plot_reliability_diagram(Y_TRUE, Y_PROB, n_bins=5)

    labels = [line.get_label() for line in ax.get_lines()]
    assert labels[0] == "Perfectly calibrated"
    assert str(labels[1]).startswith("Model (ECE = ")
    assert len(ax.patches) == 5
    assert ax.get_xlim() == (0.0, 1.0)
    assert ax.get_title() == "Reliability diagram"


def test_draws_on_given_axes_with_a_custom_label_and_no_histogram():
    _, ax = plt.subplots()

    returned = plot_reliability_diagram(
        Y_TRUE, Y_PROB, ax=ax, label="Naive Bayes", show_counts=False
    )

    assert returned is ax
    assert ax.get_lines()[1].get_label() == "Naive Bayes"
    assert len(ax.patches) == 0


def test_several_models_share_one_diagonal():
    _, ax = plt.subplots()

    plot_reliability_diagram(Y_TRUE, Y_PROB, ax=ax, label="First")
    plot_reliability_diagram(Y_TRUE, [0.5] * 6, ax=ax, label="Second")

    labels = [line.get_label() for line in ax.get_lines()]
    assert labels == ["Perfectly calibrated", "First", "Second"]


def test_empty_bins_are_left_out_of_the_curve():
    ax = plot_reliability_diagram([0, 1], [0.05, 0.95], n_bins=10)

    assert np.asarray(ax.get_lines()[1].get_xdata()).size == 2


def test_explains_how_to_install_matplotlib_when_it_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    with pytest.raises(ImportError, match=r'pip install "calibration-metrics\[plot\]"'):
        plot_reliability_diagram(Y_TRUE, Y_PROB)
