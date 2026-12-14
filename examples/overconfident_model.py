"""An accurate but overconfident model, measured with calibration-metrics.

Gaussian Naive Bayes assumes every feature is independent. On the breast cancer dataset that
ships with scikit-learn the features are strongly correlated, so the model counts the same
evidence many times and pushes its probabilities towards 0 and 1. It still classifies well,
but its probabilities cannot be taken at face value.

The script compares it with the same model wrapped in isotonic calibration. Every prediction
is made out of fold with 10-fold cross-validation, so no model is scored on data it saw.

Run it with:  python examples/overconfident_model.py
It prints a table and saves examples/reliability_diagram.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB

from calibration_metrics import (
    brier_decomposition,
    expected_calibration_error,
    maximum_calibration_error,
    plot_reliability_diagram,
)

N_BINS = 10
OUTPUT = Path(__file__).with_name("reliability_diagram.png")


def main() -> None:
    """Fit both models, print their metrics and save the reliability diagram."""
    X, y = load_breast_cancer(return_X_y=True)  # noqa: N806
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
    models = {
        "Naive Bayes": GaussianNB(),
        "Naive Bayes + isotonic calibration": CalibratedClassifierCV(
            GaussianNB(), method="isotonic", cv=5
        ),
    }

    print(f"Breast cancer dataset: {len(y)} samples, {int(y.sum())} benign (label 1)\n")
    print(f"{'Model':<36} {'Accuracy':>8} {'ECE':>6} {'MCE':>6} {'Brier':>6} {'Reliab.':>7}")

    fig, ax = plt.subplots(figsize=(6, 6))
    for name, model in models.items():
        prob = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
        accuracy = float(np.mean((prob >= 0.5) == y))
        ece = expected_calibration_error(y, prob, n_bins=N_BINS)
        mce = maximum_calibration_error(y, prob, n_bins=N_BINS)
        parts = brier_decomposition(y, prob, n_bins=N_BINS)
        print(
            f"{name:<36} {accuracy:>8.3f} {ece:>6.3f} {mce:>6.3f} "
            f"{parts.brier_score:>6.3f} {parts.reliability:>7.4f}"
        )
        share_extreme = float(np.mean((prob < 0.01) | (prob > 0.99)))
        print(f"{'':<36} {share_extreme:.0%} of predictions are below 0.01 or above 0.99")
        plot_reliability_diagram(
            y, prob, n_bins=N_BINS, ax=ax, label=f"{name} (ECE {ece:.3f})", show_counts=False
        )

    ax.set_title("Breast cancer: out-of-fold predictions")
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=100)
    print(f"\nSaved {OUTPUT.name}")


if __name__ == "__main__":
    main()
