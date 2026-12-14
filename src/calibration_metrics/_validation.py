"""Input checks shared by every public function, with messages that say how to fix the input."""

from __future__ import annotations

import warnings
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

Strategy = Literal["uniform", "quantile"]
"""How predictions are binned: equal-width (``"uniform"``) or equal-frequency (``"quantile"``)."""

_STRATEGIES: tuple[str, ...] = get_args(Strategy)
_MAX_EXAMPLES = 3


def _as_1d(values: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        # NumPy 2 raises ValueError for ragged nested lists; NumPy 1.x only warns, so the
        # warning is raised as an error here to give the same message on both.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            array = np.asarray(values)
    except (ValueError, Warning) as error:
        msg = f"{name} must be a flat sequence of numbers."
        raise ValueError(msg) from error

    if array.dtype == np.bool_:
        array = array.astype(np.float64)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        msg = f"{name} must contain real numbers, got values of type {array.dtype}."
        raise TypeError(msg)
    if array.ndim != 1:
        shape = "a single value" if array.ndim == 0 else f"an array with shape {array.shape}"
        msg = (
            f"{name} must be one-dimensional, got {shape}. "
            f"For a column vector, pass {name}.ravel(). For multi-class output, pass the "
            "probability of one class (or of the predicted class) rather than the whole matrix."
        )
        raise ValueError(msg)
    return array.astype(np.float64, copy=False)


def _examples(values: NDArray[np.float64]) -> str:
    return ", ".join(f"{value:g}" for value in values[:_MAX_EXAMPLES])


def check_probabilities(y_prob: ArrayLike) -> NDArray[np.float64]:
    """Return ``y_prob`` as a 1-D float array, or raise if it is not valid probabilities."""
    prob = _as_1d(y_prob, "y_prob")
    if prob.size == 0:
        msg = "y_prob must not be empty."
        raise ValueError(msg)
    if not np.all(np.isfinite(prob)):
        msg = "y_prob contains NaN or infinite values."
        raise ValueError(msg)
    outside = prob[(prob < 0.0) | (prob > 1.0)]
    if outside.size:
        msg = (
            f"y_prob must be between 0 and 1, but {outside.size} value(s) are outside that range "
            f"(for example {_examples(outside)}). If these are scores or logits, convert them to "
            "probabilities first."
        )
        raise ValueError(msg)
    return prob


def check_inputs(
    y_true: ArrayLike, y_prob: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate labels and probabilities together and return them as 1-D float arrays.

    Args:
        y_true: Observed outcomes, 0 or 1 (``False`` or ``True`` also work).
        y_prob: Predicted probability that each outcome is 1.

    Returns:
        The labels and the probabilities as float arrays of the same length.

    Raises:
        TypeError: If either input does not contain real numbers.
        ValueError: If the shapes differ or are not 1-D, the inputs are empty, a probability is
            outside 0 to 1 or not finite, or a label is not 0 or 1.
    """
    true = _as_1d(y_true, "y_true")
    prob = _as_1d(y_prob, "y_prob")
    if true.shape != prob.shape:
        msg = (
            "y_true and y_prob must have the same length, "
            f"got {true.shape[0]} labels and {prob.shape[0]} probabilities."
        )
        raise ValueError(msg)
    prob = check_probabilities(prob)
    invalid = np.unique(true[(true != 0.0) & (true != 1.0)])
    if invalid.size:
        msg = (
            "y_true must contain only 0 and 1 (or False and True), "
            f"but it also contains {_examples(invalid)}."
        )
        raise ValueError(msg)
    return true, prob


def check_n_bins(n_bins: int) -> int:
    """Return ``n_bins`` if it is a whole number of at least 1, otherwise raise."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int | np.integer):
        msg = f"n_bins must be a whole number, got {n_bins!r}."
        raise TypeError(msg)
    if n_bins < 1:
        msg = f"n_bins must be at least 1, got {n_bins}."
        raise ValueError(msg)
    return int(n_bins)


def check_strategy(strategy: str) -> Strategy:
    """Return ``strategy`` if it is ``"uniform"`` or ``"quantile"``, otherwise raise."""
    if strategy not in _STRATEGIES:
        msg = f"strategy must be one of {', '.join(map(repr, _STRATEGIES))}, got {strategy!r}."
        raise ValueError(msg)
    return strategy  # type: ignore[return-value]
