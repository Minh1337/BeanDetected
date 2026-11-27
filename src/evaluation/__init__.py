"""Evaluation metrics and model benchmarking utilities."""

from .metrics import evaluate_predictions, compute_roc_curves_ovr, format_classification_summary

__all__ = [
    "evaluate_predictions",
    "compute_roc_curves_ovr",
    "format_classification_summary",
]
