"""Feature engineering helpers for experiments (wraps app.feature_extractor)."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from app.feature_extractor import (
    FEATURE_NAMES,
    URLFeatures,
    extract_url_features,
    extract_features,
    extract_features_batch,
    features_to_vector,
    normalize_url,
    validate_url,
)

FeatureSetName = Literal["all", "without_trusted_apex", "security_focused"]

FEATURE_SETS: dict[FeatureSetName, tuple[str, ...]] = {
    "all": FEATURE_NAMES,
    "without_trusted_apex": tuple(
        name for name in FEATURE_NAMES if name != "is_trusted_apex_domain"
    ),
    "security_focused": (
        "has_at_symbol",
        "has_ip_address",
        "tld_trust_score",
        "is_obfuscated_host",
        "is_trusted_apex_domain",
        "subdomain_depth",
        "uses_https",
        "url_length",
        "num_dots",
        "num_hyphens",
    ),
}


def get_feature_names(feature_set: FeatureSetName = "all") -> tuple[str, ...]:
    """Return the ordered feature column names for a named feature configuration."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set '{feature_set}'. "
            f"Choose from: {sorted(FEATURE_SETS)}"
        )
    return FEATURE_SETS[feature_set]


def urls_to_feature_dataframe(
    urls: pd.Series | list[str],
    *,
    feature_set: FeatureSetName = "all",
) -> pd.DataFrame:
    """Extract URL features and return a DataFrame limited to the chosen feature set."""
    url_list = urls.tolist() if isinstance(urls, pd.Series) else list(urls)
    feature_records = [extract_url_features(url) for url in url_list]
    full_frame = pd.DataFrame.from_records(feature_records, columns=list(FEATURE_NAMES))
    columns = list(get_feature_names(feature_set))
    return full_frame[columns]


def apply_feature_config(
    features: pd.DataFrame,
    feature_set: FeatureSetName = "all",
) -> pd.DataFrame:
    """Select columns from an existing feature matrix according to a feature set."""
    columns = list(get_feature_names(feature_set))
    missing = set(columns) - set(features.columns)
    if missing:
        raise ValueError(f"Feature matrix is missing columns: {sorted(missing)}")
    return features[columns]


__all__ = [
    "FEATURE_NAMES",
    "FEATURE_SETS",
    "FeatureSetName",
    "URLFeatures",
    "apply_feature_config",
    "extract_features",
    "extract_features_batch",
    "extract_url_features",
    "features_to_vector",
    "get_feature_names",
    "normalize_url",
    "urls_to_feature_dataframe",
    "validate_url",
]
