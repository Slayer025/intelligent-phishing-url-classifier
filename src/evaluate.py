"""Evaluation utilities for experiments (wraps ml.evaluate and ml.train)."""

from __future__ import annotations

from ml.evaluate import (
    EvaluationMetrics,
    compute_metrics,
    evaluate_model,
    evaluate_predictions,
    plot_confusion_matrix,
    print_metrics,
)
from ml.train import evaluate_classifier, predict_with_threshold

__all__ = [
    "EvaluationMetrics",
    "compute_metrics",
    "evaluate_classifier",
    "evaluate_model",
    "evaluate_predictions",
    "plot_confusion_matrix",
    "predict_with_threshold",
    "print_metrics",
]
