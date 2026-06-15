"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from app.feature_extractor import FEATURE_NAMES, extract_url_features
from app.main import app
from app.model_artifact import ModelArtifact
from ml.dataset_loader import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TLD_CACHE_DIR = PROJECT_ROOT / ".cache" / "tldextract"
TLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TLDEXTRACT_CACHE", str(TLD_CACHE_DIR))


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a minimal artifact-backed model for API tests."""
    df = load_dataset()
    feature_records = [extract_url_features(url) for url in df["url"].tolist()]
    x_train = pd.DataFrame(feature_records, columns=list(FEATURE_NAMES))
    y_train = df["label"].to_numpy()

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(x_train, y_train)

    artifact = ModelArtifact(
        model=model,
        threshold=0.5,
        feature_names=list(FEATURE_NAMES),
        classifier_type="random_forest",
    )

    model_dir = tmp_path_factory.mktemp("models")
    model_path = model_dir / "phishing_model.pkl"
    joblib.dump(artifact.to_dict(), model_path)
    return model_path


@pytest.fixture
def client(trained_model_path: Path) -> TestClient:
    """Provide a FastAPI TestClient backed by a loaded test model."""
    from app import main as main_module

    main_module.predictor.model_path = trained_model_path
    main_module.predictor._artifact = None
    main_module.predictor.load()

    with TestClient(app) as test_client:
        yield test_client
