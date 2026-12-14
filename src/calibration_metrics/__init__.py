"""Check whether a model's predicted probabilities can be trusted.

The main functions take observed outcomes (0 or 1) and predicted probabilities, as lists or
NumPy arrays:

- :func:`expected_calibration_error` and :func:`maximum_calibration_error`
- :func:`brier_score` and :func:`brier_decomposition`
- :func:`reliability_diagram_data` and, with matplotlib installed, :func:`plot_reliability_diagram`
"""

from __future__ import annotations

from importlib.metadata import version

from calibration_metrics._validation import Strategy
from calibration_metrics.binning import assign_bins, bin_edges
from calibration_metrics.metrics import (
    BrierDecomposition,
    brier_decomposition,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
)
from calibration_metrics.plotting import plot_reliability_diagram
from calibration_metrics.reliability import ReliabilityDiagram, reliability_diagram_data

__version__ = version("calibration-metrics")

__all__ = [
    "BrierDecomposition",
    "ReliabilityDiagram",
    "Strategy",
    "__version__",
    "assign_bins",
    "bin_edges",
    "brier_decomposition",
    "brier_score",
    "expected_calibration_error",
    "maximum_calibration_error",
    "plot_reliability_diagram",
    "reliability_diagram_data",
]
