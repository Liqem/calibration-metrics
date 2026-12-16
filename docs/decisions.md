# Decisions

Short records of the main choices: what was chosen, the alternatives, and why.

## 1. Package name `calibration-metrics`

- **Chosen:** distribution name `calibration-metrics`, import name `calibration_metrics`.
- **Alternatives:** a shorter or more distinctive name.
- **Why:** it says exactly what the package does. The name was free on PyPI when checked on 14 December 2026 (`https://pypi.org/pypi/calibration-metrics/json` returned 404). It must be checked again before publishing.

## 2. Binary outcomes only

- **Chosen:** every function takes outcomes that are 0 or 1 and the predicted probability of 1.
- **Alternatives:** accept multi-class probability matrices.
- **Why:** keeps the API small and the maths easy to check. Multi-class models can still be measured in the usual "top-label" way by passing the probability of the predicted class as `y_prob` and whether that prediction was right as `y_true`. The README shows this.

## 3. Bins include their upper edge, and the first bin includes 0

- **Chosen:** with 10 bins, 0.1 falls in the first bin and 1.0 in the last.
- **Alternatives:** bins that include their lower edge.
- **Why:** it matches `sklearn.calibration.calibration_curve`, so results can be compared directly. The tests check the per-bin values against scikit-learn.

## 4. Empty bins: skipped for equal-width, an error for equal-frequency

- **Chosen:** with `strategy="uniform"`, empty bins are allowed: they get a count of 0 and NaN statistics, and carry no weight in ECE or MCE. With `strategy="quantile"`, an empty bin raises a `ValueError` that names the empty bins and suggests fewer bins.
- **Alternatives:** silently drop or merge bins (what scikit-learn does for quantile bins); always raise.
- **Why:** empty equal-width bins are normal (a confident model leaves the middle empty). An empty equal-frequency bin means the requested binning was impossible, usually because many predictions share a value, and the user should know rather than get fewer bins than they asked for.

## 5. Equal-frequency edges from `numpy.quantile`

- **Chosen:** edges at the quantiles of the predictions (linear interpolation), with the outer edges set to 0 and 1.
- **Alternatives:** split the sorted predictions into equal chunks, which can put identical values in different bins.
- **Why:** identical predictions always share a bin, and the edges match scikit-learn's quantile strategy.

## 6. ECE weighted by bin size, MCE over non-empty bins

- **Chosen:** ECE is the bin-size-weighted mean absolute gap; MCE is the largest gap in a bin that has predictions. Default 10 bins.
- **Alternatives:** squared (L2) gaps; debiased estimators.
- **Why:** these are the standard definitions (Naeini et al. 2015; Guo et al. 2017), so results are comparable with papers and other tools.

## 7. Brier decomposition that adds up exactly

- **Chosen:** Murphy's reliability, resolution and uncertainty over binned predictions, plus the within-bin variance and covariance terms, so that `brier_score = reliability - resolution + uncertainty + within_bin_variance - within_bin_covariance` holds exactly.
- **Alternatives:** report only the three Murphy terms, which only add up when every prediction in a bin is identical.
- **Why:** a decomposition that does not add up is confusing. A Hypothesis test checks the identity on random inputs.

## 8. Plain `ValueError` and `TypeError`

- **Chosen:** built-in exceptions with messages that say what was wrong and how to fix it.
- **Alternatives:** a custom exception hierarchy.
- **Why:** callers already catch these, and the messages carry the useful detail. A custom hierarchy would add API surface for little benefit.

## 9. Results as Python floats and frozen dataclasses

- **Chosen:** metrics return `float`; the reliability data and Brier decomposition are frozen dataclasses with named fields.
- **Alternatives:** NumPy scalars; tuples; dictionaries.
- **Why:** named fields are self-documenting, and plain floats print and compare cleanly.

## 10. Packaging: hatchling, src layout, optional plot extra

- **Chosen:** `pyproject.toml` with hatchling, a `src/` layout, NumPy as the only required dependency, matplotlib behind the `plot` extra and imported only when plotting. Development tools are in PEP 735 dependency groups.
- **Alternatives:** setuptools; Poetry; matplotlib as a required dependency.
- **Why:** the src layout makes tests run against the installed package, and keeping matplotlib optional keeps the install small for people who only need the numbers.

## 11. Strict typing for the library, relaxed signatures for tests

- **Chosen:** `mypy --strict` for the package and the example; tests are type checked but test functions need not be annotated.
- **Alternatives:** pyright; strict everywhere.
- **Why:** the public API is fully typed (`py.typed` is shipped); annotating every pytest function adds noise without catching bugs.

## 12. Three independent checks on the numbers

- **Chosen:** hand-worked examples, comparison with scikit-learn's `calibration_curve` and `brier_score_loss`, and a deliberately simple loop-based ECE used as a reference in property tests.
- **Alternatives:** trust the implementation and test only shapes.
- **Why:** a metrics library is only useful if its numbers are right. scikit-learn is a test-only dependency.

## 13. 100% coverage gate and an oldest-dependencies job

- **Chosen:** CI fails below 100% line and branch coverage, tests Python 3.10 to 3.14 on Linux plus Windows and macOS, and runs the tests once with the oldest supported NumPy and matplotlib.
- **Alternatives:** test only the latest versions.
- **Why:** the package claims to support those versions in its metadata, so CI proves it.

## 14. Worked example: Gaussian Naive Bayes on the breast cancer dataset

- **Chosen:** scikit-learn's built-in breast cancer data, out-of-fold predictions from 10-fold cross-validation, comparing Gaussian Naive Bayes with the same model after isotonic calibration.
- **Alternatives:** a synthetic dataset; a dataset that has to be downloaded.
- **Why:** it needs no download, and Naive Bayes is a well known example of a model that ranks well but is overconfident because it treats correlated features as independent.

## 15. Trusted publishing for releases

- **Chosen:** a release workflow that runs only for `v*` tags, checks the tag matches the version in `pyproject.toml`, runs the tests, builds and checks the distribution, and publishes with PyPI trusted publishing (OpenID Connect) from a protected `pypi` environment.
- **Alternatives:** an API token stored as a repository secret.
- **Why:** no long-lived secret to leak or rotate. Nothing has been published; the steps are in `STATUS.md`.
