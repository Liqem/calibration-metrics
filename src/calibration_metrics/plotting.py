"""Optional matplotlib plotting. Install with ``pip install "calibration-metrics[plot]"``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from calibration_metrics._validation import Strategy
from calibration_metrics.metrics import expected_calibration_error
from calibration_metrics.reliability import reliability_diagram_data

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_DIAGONAL_LABEL = "Perfectly calibrated"


def plot_reliability_diagram(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
    ax: Axes | None = None,
    label: str | None = None,
    show_counts: bool = True,
) -> Axes:
    """Draw a reliability diagram: observed frequency against mean predicted probability per bin.

    Points on the dashed diagonal are perfectly calibrated. Points below it mean the model is
    overconfident about outcome 1 (it predicts higher probabilities than it should); points above
    it mean it is underconfident.

    Args:
        y_true: Observed outcomes, 0 or 1.
        y_prob: Predicted probability that each outcome is 1.
        n_bins: Number of bins.
        strategy: ``"uniform"`` (equal-width bins) or ``"quantile"`` (equal-frequency bins).
        ax: Axes to draw on. A new figure is created if not given.
        label: Legend label for the model. Defaults to one showing the ECE.
        show_counts: Also draw a light histogram of how many predictions fall in each bin.

    Call it again with the same ``ax`` to compare several models on one chart; the diagonal is
    only drawn once.

    Returns:
        The axes that were drawn on, so you can add more curves or save the figure.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError as error:
        msg = (
            "plot_reliability_diagram needs matplotlib. "
            'Install it with: pip install "calibration-metrics[plot]"'
        )
        raise ImportError(msg) from error

    data = reliability_diagram_data(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    if label is None:
        ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins, strategy=strategy)
        label = f"Model (ECE = {ece:.3f})"

    nonempty = data.count > 0
    if not any(line.get_label() == _DIAGONAL_LABEL for line in ax.get_lines()):
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label=_DIAGONAL_LABEL)
    ax.plot(
        data.mean_predicted[nonempty],
        data.observed_frequency[nonempty],
        marker="o",
        label=label,
    )
    if show_counts:
        share = data.count / data.n_samples
        ax.bar(
            data.bin_lower,
            share,
            width=data.bin_upper - data.bin_lower,
            align="edge",
            alpha=0.2,
            color="grey",
            label="Share of predictions",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left")
    return ax
