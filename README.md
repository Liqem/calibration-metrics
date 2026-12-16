# calibration-metrics

[![CI](https://github.com/Liqem/calibration-metrics/actions/workflows/ci.yml/badge.svg)](https://github.com/Liqem/calibration-metrics/actions/workflows/ci.yml)

A small, fully typed Python library for checking whether a model's predicted probabilities can be trusted. It computes the Expected and Maximum Calibration Error, the Brier score and its decomposition, and the data for reliability diagrams, with an optional matplotlib plot.

## What calibration means

Many models output a probability as well as a prediction: "70% chance this email is spam". A model is **well calibrated** when those numbers mean what they say: of all the emails it gave 70%, about 70% really are spam.

Accuracy does not tell you this. A model can be right 94% of the time and still be **overconfident**, saying 99.9% when it is really right only 90% of the time at that level. That matters whenever the probability itself is used: setting a threshold, ranking risks, deciding when to ask a human, or combining the model with costs and benefits.

The usual check groups predictions into bins (for example 0 to 0.1, 0.1 to 0.2, ...) and compares, in each bin, the average predicted probability with how often the outcome actually happened:

- **Expected Calibration Error (ECE):** the average gap across bins, weighted by how many predictions are in each. 0 is perfect.
- **Maximum Calibration Error (MCE):** the largest gap in any bin, for when the worst case matters.
- **Brier score:** the mean squared difference between probability and outcome. It needs no bins and rewards both calibration and being able to tell outcomes apart. Its **decomposition** separates the two: *reliability* (calibration error, lower is better), *resolution* (how well the model separates outcomes, higher is better) and *uncertainty* (how hard the data is, which no model can change).
- **Reliability diagram:** the per-bin averages plotted against each other. A calibrated model sits on the diagonal.

## Installation

The package is not on PyPI yet. Install it from this repository (Python 3.10 or newer):

```bash
pip install "calibration-metrics @ git+https://github.com/Liqem/calibration-metrics"
pip install "calibration-metrics[plot] @ git+https://github.com/Liqem/calibration-metrics"   # with plotting
```

Once published it will be `pip install calibration-metrics` (or `calibration-metrics[plot]`). NumPy is the only required dependency; matplotlib is only needed for plotting.

## Quick start

```python
from calibration_metrics import brier_score, expected_calibration_error, reliability_diagram_data

y_true = [0, 0, 1, 1, 1, 0, 1, 1, 0, 1]  # what actually happened
y_prob = [0.1, 0.3, 0.8, 0.9, 0.6, 0.7, 0.95, 0.4, 0.2, 0.85]  # what the model predicted

print(
    f"ECE {expected_calibration_error(y_true, y_prob, n_bins=5):.3f}, Brier {brier_score(y_true, y_prob):.3f}"
)
bins = reliability_diagram_data(y_true, y_prob, n_bins=5)
for lo, hi, pred, seen, n in zip(
    bins.bin_lower, bins.bin_upper, bins.mean_predicted, bins.observed_frequency, bins.count
):
    print(f"{lo:.1f} to {hi:.1f}: predicted {pred:.2f}, observed {seen:.2f} ({n} predictions)")
```

Output:

```text
ECE 0.180, Brier 0.122
0.0 to 0.2: predicted 0.15, observed 0.00 (2 predictions)
0.2 to 0.4: predicted 0.35, observed 0.50 (2 predictions)
0.4 to 0.6: predicted 0.60, observed 1.00 (1 predictions)
0.6 to 0.8: predicted 0.75, observed 0.50 (2 predictions)
0.8 to 1.0: predicted 0.90, observed 1.00 (3 predictions)
```

Lists and NumPy arrays both work. For a multi-class model, pass the probability of the predicted class as `y_prob` and whether that prediction was correct (1 or 0) as `y_true`; this is the usual "top-label" calibration.

## API

| Function | Returns |
|----------|---------|
| `expected_calibration_error(y_true, y_prob, *, n_bins=10, strategy="uniform")` | ECE as a float |
| `maximum_calibration_error(y_true, y_prob, *, n_bins=10, strategy="uniform")` | MCE as a float |
| `brier_score(y_true, y_prob)` | Brier score as a float |
| `brier_decomposition(y_true, y_prob, *, n_bins=10, strategy="uniform")` | `BrierDecomposition` with `reliability`, `resolution`, `uncertainty` and the two within-bin terms, which add up exactly to `brier_score` |
| `reliability_diagram_data(y_true, y_prob, *, n_bins=10, strategy="uniform")` | `ReliabilityDiagram` with per-bin `bin_lower`, `bin_upper`, `mean_predicted`, `observed_frequency`, `count`, plus `gap` and `to_rows()` |
| `plot_reliability_diagram(y_true, y_prob, *, n_bins=10, strategy="uniform", ax=None, label=None, show_counts=True)` | a matplotlib `Axes` (needs the `plot` extra) |
| `bin_edges(...)`, `assign_bins(...)` | the binning used by everything above |

**Binning strategies.** `"uniform"` makes bins of equal width; some may be empty, and empty bins are simply left out of ECE and MCE. `"quantile"` makes bins with (nearly) equal numbers of predictions, which gives steadier estimates when predictions bunch up; if that is impossible because too many predictions share a value, you get an error telling you to use fewer bins. Bins include their upper edge, the same as scikit-learn's `calibration_curve`.

**Input checks.** Wrong shapes, mismatched lengths, empty input, NaN, probabilities outside 0 to 1 and labels other than 0 and 1 raise a `ValueError` (or `TypeError` for non-numbers) that says how to fix it, for example:

```text
ValueError: y_prob must be between 0 and 1, but 1 value(s) are outside that range (for example 1.3). If these are scores or logits, convert them to probabilities first.
```

Every public function has a docstring, and all except the plotting function include a tested example.

## Worked example: accurate but overconfident

[examples/overconfident_model.py](examples/overconfident_model.py) uses scikit-learn's built-in breast cancer dataset (569 samples, no download needed). Gaussian Naive Bayes assumes the 30 features are independent, but many are strongly correlated, so it counts the same evidence several times and becomes far too sure of itself. The script scores it with out-of-fold predictions from 10-fold cross-validation and compares it with the same model wrapped in isotonic calibration.

Output of `python examples/overconfident_model.py`:

```text
Breast cancer dataset: 569 samples, 357 benign (label 1)

Model                                Accuracy    ECE    MCE  Brier Reliab.
Naive Bayes                             0.938  0.056  0.403  0.057  0.0045
                                     95% of predictions are below 0.01 or above 0.99
Naive Bayes + isotonic calibration      0.935  0.020  0.403  0.043  0.0034
                                     50% of predictions are below 0.01 or above 0.99
```

![Reliability diagram of the two models](examples/reliability_diagram.png)

What it shows:

- Naive Bayes is **accurate** (93.8%) but **overconfident**: 95% of its predictions are below 1% or above 99%, which a model that is wrong 6% of the time cannot justify. Its ECE is 0.056.
- Calibration keeps accuracy almost the same (93.5%) but cuts the ECE by about two thirds, to 0.020, and improves the Brier score from 0.057 to 0.043.
- Both models have the same MCE (0.403). With only 569 samples, the middle bins hold very few predictions, so the worst single bin is noisy. That is why ECE, which weights bins by size, is the more useful summary here, and why the diagram should be read together with the bin counts.

## Development

```bash
python -m venv .venv && source .venv/bin/activate     # on Windows: .venv\Scripts\activate
pip install -e ".[plot]" --group dev                   # needs pip 25.1 or newer
ruff check . && ruff format --check .                 # lint and formatting
mypy                                                  # strict type checking
pytest --doctest-modules src tests --cov              # tests, fails below 100% coverage
```

## Test results

From GitHub Actions. Each run executes the test suite (73 tests, including Hypothesis property tests) plus the 7 docstring examples, with branch coverage:

| Job | Result |
|-----|--------|
| Python 3.10, 3.11, 3.12, 3.13, 3.14 on Ubuntu | 80 passed on each, 100% coverage |
| Python 3.12 on Windows and macOS | 80 passed, 100% coverage |
| Python 3.10 with the oldest supported NumPy (1.23.5), matplotlib (3.6.3) and scikit-learn (1.3.2) | 80 passed, 100% coverage |
| `ruff check`, `ruff format --check`, `mypy --strict` | clean |
| `python -m build` and `twine check --strict` | passed |

The oldest-dependencies job earned its place: it found that NumPy 1.x only warns about ragged input instead of raising, which is now handled.

The numbers are cross-checked three ways: hand-worked examples, scikit-learn's `calibration_curve` and `brier_score_loss`, and an independent loop-based ECE used in property tests. Hypothesis checks, among other things, that a perfectly calibrated sample of 20,000 predictions gives an ECE below 0.03 and that the Brier decomposition always adds up.

## Project notes

- Design decisions and the alternatives considered: [docs/decisions.md](docs/decisions.md)
- Release status and how to publish to PyPI: [STATUS.md](STATUS.md)

## Licence

[MIT](LICENSE)
