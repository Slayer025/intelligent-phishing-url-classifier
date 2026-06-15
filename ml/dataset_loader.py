"""Dataset metadata and PhishTank/UNB import helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "phishing_urls.csv"
PHISHTANK_RAW_PATH = PROJECT_ROOT / "data" / "phishtank_online_valid.csv"
BENIGN_RAW_PATH = PROJECT_ROOT / "data" / "unb_benign_urls.csv"

REQUIRED_COLUMNS: tuple[str, ...] = ("url", "label")
LABEL_LEGITIMATE = 0
LABEL_PHISHING = 1
VALID_LABELS = {LABEL_LEGITIMATE, LABEL_PHISHING}

# Public dataset provenance (documented in README).
DATASET_NAME = "PhishTank + UNB CIC URL-2016 Benign URLs"
PHISHTANK_SOURCE_URL = "http://data.phishtank.com/data/online-valid.csv"
PHISHTANK_ATTRIBUTION = (
    "Phishing URLs from PhishTank (OpenDNS/Cisco Talos). "
    "Community-verified phishing feed. https://www.phishtank.com/"
)
BENIGN_SOURCE_URL = "https://www.unb.ca/cic/datasets/url-2016.html"
BENIGN_ATTRIBUTION = (
    "Legitimate URLs from the University of New Brunswick CIC URL-2016 benign list. "
    "https://www.unb.ca/cic/datasets/url-2016.html"
)
DATASET_ATTRIBUTION = f"{PHISHTANK_ATTRIBUTION} {BENIGN_ATTRIBUTION}"


@dataclass(frozen=True)
class DatasetMetadata:
    """Documented dataset source and class distribution."""

    name: str
    total_records: int
    legitimate_count: int
    phishing_count: int
    phishtank_source_url: str
    benign_source_url: str
    attribution: str
    preprocessing_steps: tuple[str, ...]

    def as_dict(self) -> dict[str, str | int | list[str]]:
        return {
            "name": self.name,
            "total_records": self.total_records,
            "legitimate_count": self.legitimate_count,
            "phishing_count": self.phishing_count,
            "phishtank_source_url": self.phishtank_source_url,
            "benign_source_url": self.benign_source_url,
            "attribution": self.attribution,
            "preprocessing_steps": list(self.preprocessing_steps),
        }


PREPROCESSING_STEPS: tuple[str, ...] = (
    "Load PhishTank verified online URLs (label=1) and UNB benign URLs (label=0).",
    "Merge curated trusted apex-domain legitimate URLs to cover short HTTPS URLs.",
    "Strip whitespace and drop rows with missing URL values.",
    "Remove duplicate URLs (first occurrence retained).",
    "Cast labels to integers and validate binary labels {0, 1}.",
    "Write merged training file as data/phishing_urls.csv with columns: url, label.",
)


@dataclass(frozen=True)
class DatasetSummary:
    """Summary statistics for a loaded phishing URL dataset."""

    total_records: int
    legitimate_count: int
    phishing_count: int

    def as_dict(self) -> dict[str, int]:
        return {
            "total_records": self.total_records,
            "legitimate_count": self.legitimate_count,
            "phishing_count": self.phishing_count,
        }


def validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure the dataset contains all required columns."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")


def validate_labels(df: pd.DataFrame) -> None:
    """Ensure labels are binary integers (0 = legitimate, 1 = phishing)."""
    invalid_mask = ~df["label"].isin(VALID_LABELS)
    if invalid_mask.any():
        invalid_values = sorted(df.loc[invalid_mask, "label"].unique().tolist())
        raise ValueError(
            f"Labels must be {LABEL_LEGITIMATE} (legitimate) or "
            f"{LABEL_PHISHING} (phishing). Found invalid values: {invalid_values}"
        )


def drop_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with missing values in required columns."""
    before_count = len(df)
    cleaned = df.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    removed = before_count - len(cleaned)

    if removed:
        logger.warning("Removed %d row(s) with missing values.", removed)
    else:
        logger.info("No rows with missing values found.")

    return cleaned


def drop_duplicate_urls(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate URLs, keeping the first occurrence."""
    before_count = len(df)
    cleaned = df.drop_duplicates(subset=["url"], keep="first").copy()
    removed = before_count - len(cleaned)

    if removed:
        logger.warning("Removed %d duplicate URL row(s).", removed)
    else:
        logger.info("No duplicate URLs found.")

    return cleaned


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize URL and label columns to a consistent format."""
    normalized = df.copy()
    normalized["url"] = normalized["url"].astype(str).str.strip()
    normalized["label"] = normalized["label"].astype(int)
    return normalized.reset_index(drop=True)


def build_dataset_summary(df: pd.DataFrame) -> DatasetSummary:
    """Compute dataset summary statistics."""
    return DatasetSummary(
        total_records=len(df),
        legitimate_count=int((df["label"] == LABEL_LEGITIMATE).sum()),
        phishing_count=int((df["label"] == LABEL_PHISHING).sum()),
    )


def get_dataset_metadata(df: pd.DataFrame) -> DatasetMetadata:
    """Return documented dataset metadata including class distribution."""
    summary = build_dataset_summary(df)
    return DatasetMetadata(
        name=DATASET_NAME,
        total_records=summary.total_records,
        legitimate_count=summary.legitimate_count,
        phishing_count=summary.phishing_count,
        phishtank_source_url=PHISHTANK_SOURCE_URL,
        benign_source_url=BENIGN_SOURCE_URL,
        attribution=DATASET_ATTRIBUTION,
        preprocessing_steps=PREPROCESSING_STEPS,
    )


def log_dataset_summary(summary: DatasetSummary) -> None:
    """Log dataset summary statistics."""
    logger.info("Dataset summary:")
    logger.info("  Total records:     %d", summary.total_records)
    logger.info("  Legitimate count:  %d", summary.legitimate_count)
    logger.info("  Phishing count:    %d", summary.phishing_count)


def log_dataset_metadata(metadata: DatasetMetadata) -> None:
    """Log dataset source and preprocessing information."""
    logger.info("Dataset: %s", metadata.name)
    logger.info("  PhishTank source: %s", metadata.phishtank_source_url)
    logger.info("  Benign source:    %s", metadata.benign_source_url)
    logger.info("  Class distribution: %d legitimate, %d phishing", metadata.legitimate_count, metadata.phishing_count)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and clean a raw dataset DataFrame.

    Steps:
        1. Validate required columns
        2. Drop rows with missing values
        3. Normalize columns
        4. Validate labels
        5. Drop duplicate URLs
    """
    validate_required_columns(df)

    cleaned = drop_missing_values(df)
    cleaned = normalize_dataset(cleaned)
    validate_labels(cleaned)
    cleaned = drop_duplicate_urls(cleaned)

    return cleaned.reset_index(drop=True)


def augment_with_trusted_urls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append curated trusted legitimate apex-domain URLs to a labeled dataset.

    Ensures the training set includes short HTTPS legitimate URLs that the UNB
    benign list does not provide (e.g. ``https://google.com``).
    """
    from ml.attack_pattern_urls import load_attack_pattern_urls
    from ml.trusted_urls import load_trusted_legitimate_urls

    trusted_df = load_trusted_legitimate_urls()
    attack_df = load_attack_pattern_urls()
    combined = pd.concat([df, trusted_df, attack_df], ignore_index=True)
    return clean_dataset(combined)


def load_phishtank_urls(csv_path: Path | str) -> pd.DataFrame:
    """
    Load URLs from a PhishTank ``online-valid.csv`` export.

    PhishTank schema includes a ``url`` column; all rows are labeled phishing.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"PhishTank export not found at {path}")

    df = pd.read_csv(path)
    if "url" not in df.columns:
        raise ValueError(f"PhishTank export at {path} is missing 'url' column.")

    urls = df["url"].astype(str).str.strip()
    return pd.DataFrame({"url": urls, "label": LABEL_PHISHING})


def load_benign_url_list(csv_path: Path | str) -> pd.DataFrame:
    """
    Load legitimate URLs from the UNB CIC benign list (one URL per line, no header).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Benign URL list not found at {path}")

    urls = pd.read_csv(path, header=None, names=["url"])["url"].astype(str).str.strip()
    return pd.DataFrame({"url": urls, "label": LABEL_LEGITIMATE})


def load_dataset(csv_path: Path | str | None = None) -> pd.DataFrame:
    """
    Load the phishing URL training dataset from CSV and return a cleaned DataFrame.

    Expected CSV format:
        - url: URL string
        - label: 0 (legitimate) or 1 (phishing)

    Source:
        PhishTank verified phishing URLs + UNB CIC URL-2016 benign URLs.
        See README.md for attribution and preprocessing details.
    """
    path = Path(csv_path) if csv_path else DEFAULT_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run `python -m ml.prepare_dataset` to build data/phishing_urls.csv."
        )

    logger.info("Loading dataset from %s", path)
    raw_df = pd.read_csv(path)
    logger.info("Read %d raw record(s) from CSV.", len(raw_df))

    cleaned_df = clean_dataset(raw_df)

    summary = build_dataset_summary(cleaned_df)
    log_dataset_summary(summary)
    log_dataset_metadata(get_dataset_metadata(cleaned_df))

    return cleaned_df


def split_train_val_test(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/validation/test split on the raw URL dataset.

    Default proportions: 60% train, 20% validation, 20% test.
    """
    from sklearn.model_selection import train_test_split

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1.")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size must be less than 1.")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    # Convert global validation fraction to a fraction of the train+val pool.
    val_fraction_of_train_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_fraction_of_train_val,
        random_state=random_state,
        stratify=train_val_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def train_test_split_dataframe(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split on the raw URL dataset."""
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
