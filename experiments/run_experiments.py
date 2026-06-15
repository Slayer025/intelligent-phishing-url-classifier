#!/usr/bin/env python3
"""Automated experiment runner for phishing URL classifier benchmarking."""

from __future__ import annotations

import csv
import inspect
import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.feature_extractor import extract_url_features
from app.main import app
from ml.dataset_loader import load_dataset
from src.evaluate import compute_metrics, predict_with_threshold
from src.features import get_feature_names
from src.train import (
    ExperimentConfig,
    iter_experiment_configs,
    save_experiment_artifact,
    train_experiment,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

EXPERIMENTS_DIR = Path(__file__).resolve().parent
FIXTURES_PATH = EXPERIMENTS_DIR / "fixtures" / "requirements_test_data.json"
SUMMARY_PATH = EXPERIMENTS_DIR / "summary.csv"
REQUIREMENTS_PATH = EXPERIMENTS_DIR / "requirements_report.json"
BEST_MODEL_PATH = EXPERIMENTS_DIR / "best_model.pkl"


def load_requirements_fixtures() -> dict[str, Any]:
    """Load automated requirement validation test data."""
    with FIXTURES_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_url_feature_extraction(fixtures: dict[str, Any]) -> dict[str, Any]:
    """Verify URL feature extraction against fixture expectations."""
    failures: list[str] = []
    checked = 0

    for case in fixtures["url_feature_checks"]:
        actual = extract_url_features(case["url"])
        for key in case["required_keys"]:
            checked += 1
            expected_value = case["expected"][key]
            actual_value = actual[key]
            if actual_value != expected_value:
                failures.append(
                    f"{case['id']}.{key}: expected {expected_value}, got {actual_value}"
                )

    return {
        "name": "url_feature_extraction",
        "passed": not failures,
        "checks_run": checked,
        "fixture_cases": len(fixtures["url_feature_checks"]),
        "failures": failures,
    }


def validate_evaluation_module() -> dict[str, Any]:
    """Verify evaluation computes confusion matrix and false negatives."""
    failures: list[str] = []

    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 0, 1])
    metrics = compute_metrics(y_true, y_pred)

    if not hasattr(metrics, "confusion_matrix"):
        failures.append("EvaluationMetrics missing confusion_matrix attribute.")
    elif metrics.confusion_matrix is None:
        failures.append("confusion_matrix is None.")

    if not hasattr(metrics, "false_negatives"):
        failures.append("EvaluationMetrics missing false_negatives attribute.")
    elif metrics.false_negatives != 1:
        failures.append(
            f"false_negatives computation incorrect: expected 1, got {metrics.false_negatives}"
        )

    source = inspect.getsource(compute_metrics)
    if "confusion_matrix" not in source:
        failures.append("compute_metrics source does not reference confusion_matrix.")
    if "false_negatives" not in source:
        failures.append("compute_metrics source does not reference false_negatives.")

    return {
        "name": "evaluation_confusion_matrix_and_false_negatives",
        "passed": not failures,
        "failures": failures,
    }


def validate_fastapi_endpoint(fixtures: dict[str, Any]) -> dict[str, Any]:
    """Verify the FastAPI /predict endpoint exists and accepts URL payloads."""
    failures: list[str] = []
    endpoint = fixtures["api_endpoint"]

    route_paths = {route.path for route in app.routes if hasattr(route, "methods")}
    if endpoint not in route_paths:
        failures.append(f"Endpoint {endpoint} not registered in FastAPI app.")

    return {
        "name": "fastapi_predict_endpoint",
        "passed": not failures,
        "endpoint": endpoint,
        "failures": failures,
    }


def validate_cli_module() -> dict[str, Any]:
    """Verify the CLI module is importable and exposes a main entry point."""
    failures: list[str] = []

    try:
        from app.cli import build_parser, main as cli_main
    except ImportError as exc:
        failures.append(f"Failed to import app.cli: {exc}")
        return {
            "name": "cli_module_available",
            "passed": False,
            "failures": failures,
        }

    parser = build_parser()
    if not parser:
        failures.append("CLI parser could not be built.")

    if not callable(cli_main):
        failures.append("CLI main is not callable.")

    return {
        "name": "cli_module_available",
        "passed": not failures,
        "failures": failures,
    }


def run_requirement_checks(
    phase: str,
    *,
    model: Any | None = None,
    threshold: float | None = None,
    feature_names: list[str] | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run automated requirement validation for a given phase."""
    fixtures = load_requirements_fixtures()
    checks: list[dict[str, Any]] = [
        validate_url_feature_extraction(fixtures),
        validate_evaluation_module(),
        validate_fastapi_endpoint(fixtures),
        validate_cli_module(),
    ]

    if phase == "post_training" and model is not None and threshold is not None:
        checks.append(
            validate_model_classification(
                model,
                threshold,
                feature_names or list(get_feature_names("all")),
                fixtures,
            )
        )
        if model_path is not None:
            checks.append(validate_cli_prediction(model_path, fixtures))
            checks.append(validate_api_prediction(model_path, fixtures))

    failures = [check for check in checks if not check["passed"]]
    return {
        "phase": phase,
        "timestamp": datetime.now(UTC).isoformat(),
        "fixture_source": str(FIXTURES_PATH),
        "all_passed": not failures,
        "checks": checks,
        "failed_checks": [check["name"] for check in failures],
    }


def validate_model_classification(
    model: Any,
    threshold: float,
    feature_names: list[str],
    fixtures: dict[str, Any],
) -> dict[str, Any]:
    """Verify the model classifies fixture URLs and catches all phishing samples."""
    failures: list[str] = []
    phishing_correct = 0
    phishing_total = 0
    legitimate_correct = 0
    legitimate_total = 0

    for sample in fixtures["classification_samples"]:
        features = extract_url_features(sample["url"])
        row = pd.DataFrame([{name: features[name] for name in feature_names}])
        predicted = int(predict_with_threshold(model, row, threshold)[0])

        if sample["label"] == 1:
            phishing_total += 1
            if predicted == 1:
                phishing_correct += 1
            else:
                failures.append(
                    f"{sample['id']}: false negative — phishing URL not detected"
                )
        else:
            legitimate_total += 1
            if predicted == 0:
                legitimate_correct += 1

    return {
        "name": "model_classifies_phishing_vs_legitimate",
        "passed": not failures,
        "phishing_detection_rate": phishing_correct / phishing_total if phishing_total else 0.0,
        "legitimate_accuracy": legitimate_correct / legitimate_total if legitimate_total else 0.0,
        "phishing_samples_tested": phishing_total,
        "legitimate_samples_tested": legitimate_total,
        "failures": failures,
    }


def validate_cli_prediction(model_path: Path, fixtures: dict[str, Any]) -> dict[str, Any]:
    """Run CLI URL prediction against fixture data via subprocess."""
    failures: list[str] = []
    test_url = fixtures["cli_test_url"]

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.cli",
            "--model-path",
            str(model_path),
            "url",
            test_url,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        failures.append(f"CLI exited with code {result.returncode}: {result.stderr.strip()}")
    else:
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            failures.append(f"CLI output is not valid JSON: {exc}")
        else:
            if payload.get("prediction") not in {"phishing", "legitimate"}:
                failures.append(
                    f"CLI prediction missing or invalid: {payload.get('prediction')}"
                )

    return {
        "name": "cli_prediction_works",
        "passed": not failures,
        "test_url": test_url,
        "failures": failures,
    }


def validate_api_prediction(model_path: Path, fixtures: dict[str, Any]) -> dict[str, Any]:
    """Verify FastAPI prediction using TestClient and the saved best model."""
    failures: list[str] = []
    test_url = fixtures["cli_test_url"]

    from app import main as main_module

    main_module.predictor.model_path = model_path
    main_module.predictor._artifact = None
    main_module.predictor.load()

    with TestClient(app) as client:
        response = client.post(fixtures["api_endpoint"], json={"url": test_url})

    if response.status_code != 200:
        failures.append(f"API returned status {response.status_code}: {response.text}")
    else:
        payload = response.json()
        if payload.get("prediction") not in {"phishing", "legitimate"}:
            failures.append(f"API prediction invalid: {payload.get('prediction')}")

    return {
        "name": "api_prediction_works",
        "passed": not failures,
        "test_url": test_url,
        "failures": failures,
    }


def metrics_to_dict(metrics: Any) -> dict[str, Any]:
    """Serialize evaluation metrics for JSON output."""
    return {
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "false_negatives": metrics.false_negatives,
        "false_negative_rate": metrics.false_negative_rate,
        "false_positives": metrics.false_positives,
        "false_positive_rate": metrics.false_positive_rate,
        "confusion_matrix": metrics.confusion_matrix,
        "threshold": metrics.threshold,
    }


def run_single_experiment(run_id: int, config: ExperimentConfig) -> dict[str, Any]:
    """Train and evaluate one experiment configuration."""
    logger.info(
        "Run %d: model=%s params=%s features=%s",
        run_id,
        config.model_type,
        config.hyperparameters,
        config.feature_set,
    )

    model, threshold, test_metrics, feature_names = train_experiment(config)
    result = {
        "run_id": run_id,
        "model_type": config.model_type,
        "hyperparameters": config.hyperparameters,
        "feature_configuration": {
            "feature_set": config.feature_set,
            "feature_names": feature_names,
            "feature_count": len(feature_names),
        },
        "metrics": metrics_to_dict(test_metrics),
    }

    output_path = EXPERIMENTS_DIR / f"run_{run_id}.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    return result


def write_summary_csv(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Write ranked summary CSV and return ranked rows."""
    ranked = sorted(
        results,
        key=lambda row: (row["metrics"]["false_negatives"], -row["metrics"]["f1"]),
    )

    rows: list[dict[str, Any]] = []
    for rank, result in enumerate(ranked, start=1):
        rows.append(
            {
                "rank": rank,
                "run_id": result["run_id"],
                "model_type": result["model_type"],
                "hyperparameters": json.dumps(result["hyperparameters"]),
                "feature_set": result["feature_configuration"]["feature_set"],
                "feature_count": result["feature_configuration"]["feature_count"],
                "accuracy": result["metrics"]["accuracy"],
                "precision": result["metrics"]["precision"],
                "recall": result["metrics"]["recall"],
                "f1": result["metrics"]["f1"],
                "false_negatives": result["metrics"]["false_negatives"],
                "false_negative_rate": result["metrics"]["false_negative_rate"],
                "threshold": result["metrics"]["threshold"],
            }
        )

    fieldnames = list(rows[0].keys()) if rows else []
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def explain_best_model(best: dict[str, Any]) -> str:
    """Generate a human-readable explanation focused on false negatives."""
    metrics = best["metrics"]
    return (
        f"{best['model_type']} with hyperparameters {best['hyperparameters']} and "
        f"feature set '{best['feature_configuration']['feature_set']}' is the best "
        f"configuration because it achieves the lowest false negatives "
        f"({metrics['false_negatives']}) on the held-out test split while maintaining "
        f"strong F1 ({metrics['f1']:.4f}) and recall ({metrics['recall']:.4f}). "
        f"In phishing detection, false negatives are missed attacks — the highest-risk "
        f"failure mode — so prioritizing configurations that minimize FN protects users "
        f"even when precision trades slightly for recall."
    )


def print_final_summary(best: dict[str, Any], explanation: str) -> None:
    """Print the final experiment summary to stdout."""
    metrics = best["metrics"]
    print("\n" + "=" * 72)
    print("EXPERIMENT BENCHMARK COMPLETE")
    print("=" * 72)
    print(f"Best run ID:          {best['run_id']}")
    print(f"Best model:           {best['model_type']}")
    print(f"Best hyperparameters: {best['hyperparameters']}")
    print(f"Feature set:          {best['feature_configuration']['feature_set']}")
    print("\nBest test metrics:")
    print(f"  Accuracy:         {metrics['accuracy']:.4f}")
    print(f"  Precision:        {metrics['precision']:.4f}")
    print(f"  Recall:           {metrics['recall']:.4f}")
    print(f"  F1-score:         {metrics['f1']:.4f}")
    print(f"  False negatives:  {metrics['false_negatives']} (PRIMARY)")
    print(f"  Confusion matrix: {metrics['confusion_matrix']}")
    print("\nWhy this model is best for phishing detection:")
    print(explanation)
    print("=" * 72 + "\n")


def main() -> int:
    """Run all experiments and write benchmark artifacts."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    if not (PROJECT_ROOT / "data" / "phishing_urls.csv").exists():
        logger.error("Dataset not found. Ensure data/phishing_urls.csv exists.")
        return 1

    logger.info("Loaded dataset with %d URLs.", len(load_dataset()))

    pre_report = run_requirement_checks("pre_training")
    configs = iter_experiment_configs(include_ablation=True)
    results: list[dict[str, Any]] = []

    for run_id, config in enumerate(configs, start=1):
        results.append(run_single_experiment(run_id, config))

    ranked_rows = write_summary_csv(results)
    best = min(
        results,
        key=lambda row: (row["metrics"]["false_negatives"], -row["metrics"]["f1"]),
    )

    best_config = ExperimentConfig(
        model_type=best["model_type"],
        hyperparameters=best["hyperparameters"],
        feature_set=best["feature_configuration"]["feature_set"],
    )
    best_model, best_threshold, _, best_feature_names = train_experiment(best_config)
    save_experiment_artifact(
        best_model,
        best_threshold,
        best_feature_names,
        best_config,
        BEST_MODEL_PATH,
    )

    post_report = run_requirement_checks(
        "post_training",
        model=best_model,
        threshold=best_threshold,
        feature_names=best_feature_names,
        model_path=BEST_MODEL_PATH,
    )

    requirements_report = {
        "pre_training": pre_report,
        "post_training": post_report,
        "summary": {
            "total_experiments": len(results),
            "best_run_id": best["run_id"],
            "ranking_priority": ["lowest_false_negatives", "highest_f1"],
            "top_3_runs": ranked_rows[:3],
        },
    }
    with REQUIREMENTS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(requirements_report, handle, indent=2)

    explanation = explain_best_model(best)
    print_final_summary(best, explanation)

    if not pre_report["all_passed"] or not post_report["all_passed"]:
        logger.warning(
            "Some requirement checks failed. See %s",
            REQUIREMENTS_PATH,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
