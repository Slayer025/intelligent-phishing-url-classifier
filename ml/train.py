"""Train a phishing URL classifier and persist it with joblib."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.feature_extractor import FEATURE_NAMES, extract_url_features
from app.model_artifact import ModelArtifact
from ml.dataset_loader import DEFAULT_DATA_PATH, load_dataset, split_train_val_test

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "phishing_model.pkl"

LABEL_LEGITIMATE = 0
LABEL_PHISHING = 1

ClassifierType = Literal["random_forest", "logistic_regression"]


@dataclass(frozen=True)
class EvaluationMetrics:
    """Classification metrics computed on a labeled dataset split."""

    split_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    false_negatives: int
    false_negative_rate: float
    false_positives: int
    false_positive_rate: float
    confusion_matrix: list[list[int]]
    threshold: float

    def as_dict(self) -> dict[str, str | float | int | list[list[int]]]:
        return {
            "split_name": self.split_name,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "false_negatives": self.false_negatives,
            "false_negative_rate": self.false_negative_rate,
            "false_positives": self.false_positives,
            "false_positive_rate": self.false_positive_rate,
            "confusion_matrix": self.confusion_matrix,
            "threshold": self.threshold,
        }


def load_training_data(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load the labeled URL dataset with pandas."""
    return load_dataset(data_path)


def urls_to_feature_dataframe(urls: pd.Series | list[str]) -> pd.DataFrame:
    """Extract URL features and return them as a pandas DataFrame."""
    url_list = urls.tolist() if isinstance(urls, pd.Series) else list(urls)
    feature_records = [extract_url_features(url) for url in url_list]
    return pd.DataFrame.from_records(feature_records, columns=list(FEATURE_NAMES))


def build_feature_sets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Extract feature matrices and labels for train, validation, and test splits."""
    x_train = urls_to_feature_dataframe(train_df["url"])
    y_train = train_df["label"].astype(int)
    x_val = urls_to_feature_dataframe(val_df["url"])
    y_val = val_df["label"].astype(int)
    x_test = urls_to_feature_dataframe(test_df["url"])
    y_test = test_df["label"].astype(int)
    return x_train, y_train, x_val, y_val, x_test, y_test


def create_classifier(
    classifier_type: ClassifierType = "random_forest",
    random_state: int = 42,
) -> BaseEstimator:
    """Create a scikit-learn binary classifier with phishing-class emphasis."""
    class_weight = {LABEL_LEGITIMATE: 1, LABEL_PHISHING: 3}

    if classifier_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight=class_weight,
        )

    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
    )


def phishing_probabilities(model: BaseEstimator, features: pd.DataFrame) -> np.ndarray:
    """Return P(phishing) for each row."""
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    phishing_index = classes.index(LABEL_PHISHING)
    return probabilities[:, phishing_index]


def optimize_threshold(
    model: BaseEstimator,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    min_precision: float = 0.5,
) -> float:
    """
    Choose a decision threshold using the validation set only.

    Maximizes recall subject to a minimum precision constraint.
    Lower thresholds reduce false negatives (missed phishing URLs).
    """
    probs = phishing_probabilities(model, x_val)
    y_true = y_val.to_numpy()

    best_threshold = 0.5
    best_recall = -1.0

    for threshold in np.arange(0.15, 0.85, 0.05):
        y_pred = (probs >= threshold).astype(int)
        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)

        if precision >= min_precision and recall >= best_recall:
            best_recall = recall
            best_threshold = float(threshold)

    logger.info(
        "Validation threshold=%.2f selected (recall=%.4f, min_precision=%.2f).",
        best_threshold,
        best_recall,
        min_precision,
    )
    return best_threshold


def predict_with_threshold(
    model: BaseEstimator,
    features: pd.DataFrame,
    threshold: float,
) -> np.ndarray:
    """Apply a custom phishing probability threshold."""
    probs = phishing_probabilities(model, features)
    return (probs >= threshold).astype(int)


def train_classifier(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    classifier_type: ClassifierType = "random_forest",
    random_state: int = 42,
) -> BaseEstimator:
    """Fit a classifier on the training feature matrix."""
    model = create_classifier(classifier_type=classifier_type, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_classifier(
    model: BaseEstimator,
    features: pd.DataFrame,
    labels: pd.Series,
    threshold: float,
    *,
    split_name: str,
) -> EvaluationMetrics:
    """Evaluate the model on a single split using the given threshold."""
    y_true = labels.to_numpy()
    y_pred = predict_with_threshold(model, features, threshold)
    matrix = confusion_matrix(y_true, y_pred, labels=[LABEL_LEGITIMATE, LABEL_PHISHING])

    false_negatives = int(matrix[1, 0])
    false_positives = int(matrix[0, 1])
    phishing_total = int((y_true == LABEL_PHISHING).sum())
    legitimate_total = int((y_true == LABEL_LEGITIMATE).sum())
    false_negative_rate = false_negatives / phishing_total if phishing_total else 0.0
    false_positive_rate = false_positives / legitimate_total if legitimate_total else 0.0

    return EvaluationMetrics(
        split_name=split_name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        false_negatives=false_negatives,
        false_negative_rate=float(false_negative_rate),
        false_positives=false_positives,
        false_positive_rate=float(false_positive_rate),
        confusion_matrix=matrix.tolist(),
        threshold=threshold,
    )


def print_metrics(metrics: EvaluationMetrics) -> None:
    """Print evaluation metrics to stdout in a readable format."""
    matrix = np.array(metrics.confusion_matrix)

    print(f"\n=== {metrics.split_name} Metrics ===")
    print(f"Threshold:         {metrics.threshold:.2f}")
    print(f"Accuracy:          {metrics.accuracy:.4f}")
    print(f"Precision:         {metrics.precision:.4f}")
    print(f"Recall:            {metrics.recall:.4f}")
    print(f"F1 Score:          {metrics.f1:.4f}")
    print(f"False Negatives:   {metrics.false_negatives}")
    print(f"FN Rate (phishing):{metrics.false_negative_rate:.4f}")
    print(f"False Positives:   {metrics.false_positives}")
    print(f"FP Rate (legit):   {metrics.false_positive_rate:.4f}")
    print("\nConfusion Matrix:")
    print(f"{'':>14} | {'Pred Legit':>10} | {'Pred Phish':>10}")
    print("-" * 42)
    print(f"{'True Legit':>14} | {matrix[0, 0]:>10} | {matrix[0, 1]:>10}")
    print(f"{'True Phish':>14} | {matrix[1, 0]:>10} | {matrix[1, 1]:>10}")
    print("=" * 42 + "\n")


def save_model(artifact: ModelArtifact, model_path: Path | str) -> Path:
    """Persist the trained model artifact to disk using joblib."""
    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact.to_dict(), output_path)
    logger.info("Model saved to %s", output_path)
    return output_path


def train_model(
    data_path: Path | str | None = None,
    model_path: Path | str | None = None,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    classifier_type: ClassifierType = "random_forest",
    min_precision: float = 0.75,
) -> tuple[ModelArtifact, EvaluationMetrics]:
    """
    End-to-end training pipeline without data leakage.

    Workflow:
        1. Stratified train / validation / test split
        2. Train classifier on train set
        3. Tune threshold on validation set only
        4. Report final metrics on held-out test set only
    """
    output_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    dataset = load_training_data(data_path)
    logger.info("Loaded %d labeled URLs from dataset.", len(dataset))

    train_df, val_df, test_df = split_train_val_test(
        dataset,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
    logger.info(
        "Split sizes — train: %d | validation: %d | test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    x_train, y_train, x_val, y_val, x_test, y_test = build_feature_sets(
        train_df,
        val_df,
        test_df,
    )
    logger.info("Feature matrix shape (train): %s", x_train.shape)

    model = train_classifier(
        x_train,
        y_train,
        classifier_type=classifier_type,
        random_state=random_state,
    )

    threshold = optimize_threshold(
        model,
        x_val,
        y_val,
        min_precision=min_precision,
    )

    val_metrics = evaluate_classifier(
        model,
        x_val,
        y_val,
        threshold,
        split_name="Validation Set (threshold tuning)",
    )
    print_metrics(val_metrics)

    test_metrics = evaluate_classifier(
        model,
        x_test,
        y_test,
        threshold,
        split_name="Test Set (final evaluation)",
    )
    print_metrics(test_metrics)

    y_pred = predict_with_threshold(model, x_test, threshold)
    logger.info(
        "Test set classification report:\n%s",
        classification_report(
            y_test,
            y_pred,
            target_names=["legitimate", "phishing"],
            zero_division=0,
        ),
    )

    artifact = ModelArtifact(
        model=model,
        threshold=threshold,
        feature_names=list(FEATURE_NAMES),
        classifier_type=classifier_type,
    )
    save_model(artifact, output_path)

    return artifact, test_metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the training script."""
    parser = argparse.ArgumentParser(
        description="Train the Intelligent Phishing URL Classifier model."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for the held-out test set.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for validation (threshold tuning).",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--classifier",
        choices=["random_forest", "logistic_regression"],
        default="random_forest",
        help="scikit-learn classifier to train.",
    )
    parser.add_argument(
        "--min-precision",
        type=float,
        default=0.75,
        help="Minimum precision when tuning threshold on the validation set.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    train_model(
        data_path=args.data_path,
        model_path=args.model_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        classifier_type=args.classifier,
        min_precision=args.min_precision,
    )


if __name__ == "__main__":
    main()
