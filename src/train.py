"""Training pipeline with configurable hyperparameters for experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ml.dataset_loader import DEFAULT_DATA_PATH, load_dataset, split_train_val_test
from ml.train import (
    LABEL_LEGITIMATE,
    LABEL_PHISHING,
    EvaluationMetrics,
    evaluate_classifier,
    load_training_data,
    optimize_threshold,
    phishing_probabilities,
    predict_with_threshold,
    save_model,
    train_classifier,
)
from app.model_artifact import ModelArtifact
from src.features import FeatureSetName, urls_to_feature_dataframe

ClassifierType = Literal["logistic_regression", "random_forest"]


@dataclass(frozen=True)
class ExperimentConfig:
    """Single experiment hyperparameter and feature configuration."""

    model_type: ClassifierType
    hyperparameters: dict[str, Any]
    feature_set: FeatureSetName = "all"
    random_state: int = 42
    test_size: float = 0.2
    val_size: float = 0.2
    min_precision: float = 0.75


def create_classifier(
    classifier_type: ClassifierType = "random_forest",
    *,
    random_state: int = 42,
    logistic_c: float = 1.0,
    rf_n_estimators: int = 100,
) -> BaseEstimator:
    """Create a scikit-learn classifier with experiment-specific hyperparameters."""
    class_weight = {LABEL_LEGITIMATE: 1, LABEL_PHISHING: 3}

    if classifier_type == "logistic_regression":
        return LogisticRegression(
            C=logistic_c,
            max_iter=1000,
            random_state=random_state,
            class_weight=class_weight,
        )

    return RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=10,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
    )


def build_feature_sets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    feature_set: FeatureSetName = "all",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Extract feature matrices and labels for train, validation, and test splits."""
    x_train = urls_to_feature_dataframe(train_df["url"], feature_set=feature_set)
    y_train = train_df["label"].astype(int)
    x_val = urls_to_feature_dataframe(val_df["url"], feature_set=feature_set)
    y_val = val_df["label"].astype(int)
    x_test = urls_to_feature_dataframe(test_df["url"], feature_set=feature_set)
    y_test = test_df["label"].astype(int)
    return x_train, y_train, x_val, y_val, x_test, y_test


def train_experiment(
    config: ExperimentConfig,
    data_path: Path | str | None = None,
) -> tuple[BaseEstimator, float, EvaluationMetrics, list[str]]:
    """
    Train one experiment configuration and evaluate on the held-out test split.

    Returns:
        Tuple of (fitted model, tuned threshold, test metrics, feature names used).
    """
    dataset = load_training_data(data_path or DEFAULT_DATA_PATH)
    train_df, val_df, test_df = split_train_val_test(
        dataset,
        test_size=config.test_size,
        val_size=config.val_size,
        random_state=config.random_state,
    )

    x_train, y_train, x_val, y_val, x_test, y_test = build_feature_sets(
        train_df,
        val_df,
        test_df,
        feature_set=config.feature_set,
    )
    feature_names = list(x_train.columns)

    hyperparams = config.hyperparameters
    model = create_classifier(
        config.model_type,
        random_state=config.random_state,
        logistic_c=float(hyperparams.get("C", 1.0)),
        rf_n_estimators=int(hyperparams.get("n_estimators", 100)),
    )
    model.fit(x_train, y_train)

    threshold = optimize_threshold(
        model,
        x_val,
        y_val,
        min_precision=config.min_precision,
    )

    test_metrics = evaluate_classifier(
        model,
        x_test,
        y_test,
        threshold,
        split_name="test",
    )
    return model, threshold, test_metrics, feature_names


def save_experiment_artifact(
    model: BaseEstimator,
    threshold: float,
    feature_names: list[str],
    config: ExperimentConfig,
    model_path: Path | str,
) -> Path:
    """Persist a trained experiment model artifact."""
    artifact = ModelArtifact(
        model=model,
        threshold=threshold,
        feature_names=feature_names,
        classifier_type=config.model_type,
    )
    return save_model(artifact, model_path)


def iter_experiment_configs(
    *,
    include_ablation: bool = True,
) -> list[ExperimentConfig]:
    """Generate the full grid of experiment configurations."""
    configs: list[ExperimentConfig] = []
    feature_sets: list[FeatureSetName] = ["all"]
    if include_ablation:
        feature_sets.extend(["without_trusted_apex", "security_focused"])

    for feature_set in feature_sets:
        for c_value in (0.01, 0.1, 1.0, 10.0):
            configs.append(
                ExperimentConfig(
                    model_type="logistic_regression",
                    hyperparameters={"C": c_value},
                    feature_set=feature_set,
                )
            )
        for n_estimators in (50, 100, 200):
            configs.append(
                ExperimentConfig(
                    model_type="random_forest",
                    hyperparameters={"n_estimators": n_estimators},
                    feature_set=feature_set,
                )
            )
    return configs
