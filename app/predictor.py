"""Model loading and inference for phishing URL classification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, TypedDict

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from app.feature_extractor import FEATURE_NAMES, InvalidURLError, extract_url_features
from app.model_artifact import ModelArtifact, unpack_model_artifact
from app.text_analyzer import (
    InvalidTextError,
    compute_text_risk_score,
    extract_text_features,
    extract_urls_from_text,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "phishing_model.pkl"

LABEL_PHISHING: Literal["phishing"] = "phishing"
LABEL_LEGITIMATE: Literal["legitimate"] = "legitimate"
PredictionLabel = Literal["phishing", "legitimate"]

LABEL_TO_CLASS = {
    LABEL_LEGITIMATE: 0,
    LABEL_PHISHING: 1,
}


class PredictionResult(TypedDict):
    """Structured prediction output from ``predict_url``."""

    url: str
    prediction: PredictionLabel
    risk_score: int
    probability: float


class TextPredictionResult(TypedDict):
    """Prediction output for email or free-form text."""

    input_type: Literal["text", "email"]
    prediction: PredictionLabel
    risk_score: int
    probability: float
    text_risk_score: int
    extracted_urls: list[str]
    url_predictions: list[PredictionResult]


class InvalidURLPredictionError(ValueError):
    """Raised when a URL cannot be validated or featurized for prediction."""


class InvalidTextPredictionError(ValueError):
    """Raised when text/email input is invalid."""


class ModelNotLoadedError(FileNotFoundError):
    """Raised when the model artifact is missing on disk."""


class PhishingPredictor:
    """Loads a persisted scikit-learn model and runs URL/text phishing inference."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._artifact: ModelArtifact | None = None

    @property
    def is_loaded(self) -> bool:
        return self._artifact is not None

    @property
    def threshold(self) -> float:
        return self._ensure_loaded().threshold

    def load(self) -> None:
        """Load the serialized model artifact from disk."""
        if not self.model_path.exists():
            raise ModelNotLoadedError(
                f"Model file not found at {self.model_path}. "
                "Run `python -m ml.train` to train and persist a model."
            )

        logger.info("Loading model from %s", self.model_path)
        loaded = joblib.load(self.model_path)
        self._artifact = unpack_model_artifact(loaded)

    def _ensure_loaded(self) -> ModelArtifact:
        if self._artifact is None:
            self.load()
        assert self._artifact is not None
        return self._artifact

    def _build_feature_frame(self, url: str) -> pd.DataFrame:
        return pd.DataFrame([extract_url_features(url)], columns=list(FEATURE_NAMES))

    def _phishing_probability(self, model: BaseEstimator, features: pd.DataFrame) -> float:
        if not hasattr(model, "predict_proba"):
            raise ValueError("Loaded model does not support probability estimates.")

        probabilities = model.predict_proba(features)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        phishing_index = classes.index(LABEL_TO_CLASS[LABEL_PHISHING])
        return float(round(probabilities[phishing_index], 4))

    def _predict_from_probability(
        self,
        phishing_probability: float,
        threshold: float,
    ) -> tuple[PredictionLabel, int]:
        prediction: PredictionLabel = (
            LABEL_PHISHING if phishing_probability >= threshold else LABEL_LEGITIMATE
        )
        risk_score = int(round(min(1.0, max(0.0, phishing_probability)) * 100))
        return prediction, risk_score

    def predict_url(self, url: str) -> PredictionResult:
        """Classify a single URL and return prediction details."""
        artifact = self._ensure_loaded()

        try:
            features = self._build_feature_frame(url)
        except (InvalidURLError, TypeError) as exc:
            raise InvalidURLPredictionError(str(exc)) from exc

        phishing_probability = self._phishing_probability(artifact.model, features)
        prediction, risk_score = self._predict_from_probability(
            phishing_probability,
            artifact.threshold,
        )

        return PredictionResult(
            url=url.strip(),
            prediction=prediction,
            risk_score=risk_score,
            probability=phishing_probability,
        )

    def predict_text(self, text: str, *, input_type: Literal["text", "email"] = "text") -> TextPredictionResult:
        """
        Classify free-form text or email content.

        Extracts embedded URLs for ML classification and applies NLP heuristics
        to the text body for an combined risk score.
        """
        try:
            text_features = extract_text_features(text)
            extracted_urls = extract_urls_from_text(text)
        except (InvalidTextError, TypeError) as exc:
            raise InvalidTextPredictionError(str(exc)) from exc

        text_risk_score = compute_text_risk_score(text_features)
        url_predictions: list[PredictionResult] = []

        max_url_probability = 0.0
        for extracted_url in extracted_urls:
            try:
                url_result = self.predict_url(extracted_url)
                url_predictions.append(url_result)
                max_url_probability = max(max_url_probability, url_result["probability"])
            except InvalidURLPredictionError:
                logger.warning("Skipped unparseable URL in text: %s", extracted_url)

        combined_probability = max(
            max_url_probability,
            text_risk_score / 100.0,
        )
        artifact = self._ensure_loaded()
        prediction, risk_score = self._predict_from_probability(
            combined_probability,
            artifact.threshold,
        )

        if not extracted_urls and text_risk_score >= int(artifact.threshold * 100):
            prediction = LABEL_PHISHING

        return TextPredictionResult(
            input_type=input_type,
            prediction=prediction,
            risk_score=risk_score,
            probability=round(combined_probability, 4),
            text_risk_score=text_risk_score,
            extracted_urls=extracted_urls,
            url_predictions=url_predictions,
        )

    def predict_email(self, email_content: str) -> TextPredictionResult:
        """Classify HTML or plain-text email content."""
        return self.predict_text(email_content, input_type="email")

    def get_model_info(self) -> dict[str, str | bool | int | float | None]:
        """Return basic metadata about the loaded model."""
        if self._artifact is None:
            return {
                "model_path": str(self.model_path),
                "model_loaded": False,
                "feature_count": None,
                "threshold": None,
                "classifier_type": None,
            }

        feature_count = None
        if hasattr(self._artifact.model, "n_features_in_"):
            feature_count = int(self._artifact.model.n_features_in_)

        return {
            "model_path": str(self.model_path),
            "model_loaded": True,
            "feature_count": feature_count,
            "threshold": self._artifact.threshold,
            "classifier_type": self._artifact.classifier_type,
        }


_default_predictor = PhishingPredictor()


def predict_url(url: str) -> PredictionResult:
    """Classify a URL using the default persisted model."""
    return _default_predictor.predict_url(url)


def predict_text(text: str) -> TextPredictionResult:
    """Classify text content using the default persisted model."""
    return _default_predictor.predict_text(text)


def predict_email(email_content: str) -> TextPredictionResult:
    """Classify email content using the default persisted model."""
    return _default_predictor.predict_email(email_content)
