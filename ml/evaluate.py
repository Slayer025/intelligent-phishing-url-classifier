"""Evaluate classification performance for the phishing URL classifier."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.feature_extractor import FEATURE_NAMES, extract_url_features
from app.model_artifact import unpack_model_artifact
from ml.dataset_loader import DEFAULT_DATA_PATH, load_dataset, split_train_val_test
from ml.train import evaluate_classifier, predict_with_threshold, print_metrics as print_split_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "phishing_model.pkl"
DEFAULT_PLOT_PATH = Path(__file__).resolve().parent.parent / "model" / "confusion_matrix.png"

CLASS_LABELS = ("legitimate", "phishing")
POSITIVE_LABEL = 1  # phishing


@dataclass(frozen=True)
class EvaluationMetrics:
    """Classification metrics computed from ground truth and predictions."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    false_negatives: int
    false_negative_rate: float
    confusion_matrix: list[list[int]]

    def as_dict(self) -> dict[str, float | int | list[list[int]]]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "false_negatives": self.false_negatives,
            "false_negative_rate": self.false_negative_rate,
            "confusion_matrix": self.confusion_matrix,
        }


def compute_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> EvaluationMetrics:
    """
    Compute classification metrics from ground truth and predicted labels.

    Args:
        y_true: Ground truth labels (0 = legitimate, 1 = phishing).
        y_pred: Predicted labels (0 = legitimate, 1 = phishing).

    Returns:
        ``EvaluationMetrics`` with accuracy, precision, recall, F1, and confusion matrix.
    """
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)

    if y_true_array.shape != y_pred_array.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    matrix = confusion_matrix(y_true_array, y_pred_array, labels=[0, 1])
    false_negatives = int(matrix[1, 0])
    phishing_total = int((y_true_array == POSITIVE_LABEL).sum())
    false_negative_rate = false_negatives / phishing_total if phishing_total else 0.0

    return EvaluationMetrics(
        accuracy=float(accuracy_score(y_true_array, y_pred_array)),
        precision=float(
            precision_score(
                y_true_array,
                y_pred_array,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        recall=float(
            recall_score(
                y_true_array,
                y_pred_array,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        f1=float(
            f1_score(
                y_true_array,
                y_pred_array,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        false_negatives=false_negatives,
        false_negative_rate=float(false_negative_rate),
        confusion_matrix=matrix.tolist(),
    )


def print_metrics(metrics: EvaluationMetrics) -> None:
    """Print evaluation metrics in a readable format."""
    matrix = np.array(metrics.confusion_matrix)

    print("\n=== Classification Evaluation ===")
    print(f"Accuracy:          {metrics.accuracy:.4f}")
    print(f"Precision:         {metrics.precision:.4f}")
    print(f"Recall:            {metrics.recall:.4f}")
    print(f"F1 Score:          {metrics.f1:.4f}")
    print(f"False Negatives:   {metrics.false_negatives}")
    print(f"FN Rate (phishing):{metrics.false_negative_rate:.4f}")
    print("\nConfusion Matrix:")
    print(f"{'':>14} | {'Pred Legit':>10} | {'Pred Phish':>10}")
    print("-" * 42)
    print(f"{'True Legit':>14} | {matrix[0, 0]:>10} | {matrix[0, 1]:>10}")
    print(f"{'True Phish':>14} | {matrix[1, 0]:>10} | {matrix[1, 1]:>10}")
    print("=================================\n")


def plot_confusion_matrix(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    *,
    output_path: Path | str | None = None,
    show: bool = False,
    title: str = "Confusion Matrix",
) -> Path | None:
    """
    Generate an optional matplotlib confusion matrix visualization.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        output_path: File path to save the plot image. If omitted, the plot is not saved.
        show: Whether to display the plot interactively.
        title: Plot title.

    Returns:
        Path to the saved image when ``output_path`` is provided, otherwise ``None``.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for confusion matrix plots. "
            "Install it with: pip install matplotlib"
        ) from exc

    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    matrix = confusion_matrix(y_true_array, y_pred_array, labels=[0, 1])

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)

    tick_marks = np.arange(len(CLASS_LABELS))
    axis.set_xticks(tick_marks)
    axis.set_yticks(tick_marks)
    axis.set_xticklabels(CLASS_LABELS)
    axis.set_yticklabels(CLASS_LABELS)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)

    threshold = matrix.max() / 2 if matrix.max() > 0 else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(
                col,
                row,
                format(matrix[row, col], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )

    figure.tight_layout()

    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(saved_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix plot saved to %s", saved_path)

    if show:
        plt.show()
    else:
        plt.close(figure)

    return saved_path


def evaluate_predictions(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    *,
    plot_path: Path | str | None = None,
    show_plot: bool = False,
) -> EvaluationMetrics:
    """
    Compute metrics, print them, and optionally save a confusion matrix plot.
    """
    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics)

    if plot_path is not None or show_plot:
        plot_confusion_matrix(
            y_true,
            y_pred,
            output_path=plot_path,
            show=show_plot,
        )

    return metrics


def evaluate_model(
    model_path: Path | str | None = None,
    data_path: Path | str | None = None,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    plot_path: Path | str | None = None,
    show_plot: bool = False,
) -> EvaluationMetrics:
    """
    Load a persisted model and evaluate it on the held-out test split.

    Uses the same stratified train/validation/test split as ``ml.train``.
    Threshold tuning is **not** repeated here; the saved artifact threshold is used.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Train a model first with `python -m ml.train`."
        )

    logger.info("Loading model from %s", path)
    artifact = unpack_model_artifact(joblib.load(path))

    dataset = load_dataset(data_path)
    _, _, test_df = split_train_val_test(
        dataset,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    logger.info("Evaluating on %d held-out test sample(s).", len(test_df))

    feature_records = [extract_url_features(url) for url in test_df["url"].tolist()]
    x_test = pd.DataFrame(feature_records, columns=list(FEATURE_NAMES))
    y_test = test_df["label"].astype(int)

    test_metrics = evaluate_classifier(
        artifact.model,
        x_test,
        y_test,
        artifact.threshold,
        split_name="Test Set (final evaluation)",
    )
    print_split_metrics(test_metrics)

    y_pred = predict_with_threshold(artifact.model, x_test, artifact.threshold)
    if plot_path is not None or show_plot:
        plot_confusion_matrix(
            y_test,
            y_pred,
            output_path=plot_path,
            show=show_plot,
            title="Test Set Confusion Matrix",
        )

    return EvaluationMetrics(
        accuracy=test_metrics.accuracy,
        precision=test_metrics.precision,
        recall=test_metrics.recall,
        f1=test_metrics.f1,
        false_negatives=test_metrics.false_negatives,
        false_negative_rate=test_metrics.false_negative_rate,
        confusion_matrix=test_metrics.confusion_matrix,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate the Intelligent Phishing URL Classifier model."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the persisted model file.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the evaluation CSV dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data used as the test split (must match training).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Fraction of data used as the validation split (must match training).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--plot-confusion-matrix",
        action="store_true",
        help="Save a matplotlib confusion matrix plot.",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="Output path for the confusion matrix image.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the confusion matrix plot interactively.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    plot_path = args.plot_path if args.plot_confusion_matrix else None

    evaluate_model(
        model_path=args.model_path,
        data_path=args.data_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        plot_path=plot_path,
        show_plot=args.show_plot,
    )


if __name__ == "__main__":
    main()
