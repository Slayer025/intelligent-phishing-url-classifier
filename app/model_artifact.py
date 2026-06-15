"""Serialized model artifact helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator


@dataclass
class ModelArtifact:
    """Trained classifier plus inference metadata."""

    model: BaseEstimator
    threshold: float
    feature_names: list[str]
    classifier_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "threshold": self.threshold,
            "feature_names": self.feature_names,
            "classifier_type": self.classifier_type,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelArtifact:
        return cls(
            model=payload["model"],
            threshold=float(payload.get("threshold", 0.5)),
            feature_names=list(payload.get("feature_names", [])),
            classifier_type=str(payload.get("classifier_type", "unknown")),
        )


def unpack_model_artifact(loaded: BaseEstimator | dict[str, Any]) -> ModelArtifact:
    """Support both legacy bare estimators and new artifact dictionaries."""
    if isinstance(loaded, dict) and "model" in loaded:
        return ModelArtifact.from_dict(loaded)
    return ModelArtifact(
        model=loaded,
        threshold=0.5,
        feature_names=list(getattr(loaded, "feature_names_in_", []) or []),
        classifier_type=type(loaded).__name__,
    )
