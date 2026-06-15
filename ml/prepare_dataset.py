"""Build data/phishing_urls.csv from PhishTank and UNB benign URL sources."""

from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from ml.dataset_loader import (
    BENIGN_RAW_PATH,
    DEFAULT_DATA_PATH,
    PHISHTANK_RAW_PATH,
    clean_dataset,
    get_dataset_metadata,
    load_benign_url_list,
    load_phishtank_urls,
    log_dataset_metadata,
)
from ml.attack_pattern_urls import load_attack_pattern_urls
from ml.trusted_urls import load_trusted_legitimate_urls

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PHISHTANK_DOWNLOAD_URL = "http://data.phishtank.com/data/online-valid.csv.gz"
BENIGN_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/shreyagopal/"
    "Phishing-Website-Detection-by-Machine-Learning-Techniques/"
    "master/DataFiles/1.Benign_list_big_final.csv"
)


def download_file(url: str, destination: Path) -> None:
    """Download a file from a public URL."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    urllib.request.urlretrieve(url, destination)


def download_phishtank_export(destination: Path = PHISHTANK_RAW_PATH) -> Path:
    """Download and decompress the PhishTank online-valid CSV export."""
    gz_path = destination.with_suffix(".csv.gz")
    download_file(PHISHTANK_DOWNLOAD_URL, gz_path)

    with gzip.open(gz_path, "rb") as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target)

    gz_path.unlink(missing_ok=True)
    logger.info("Saved PhishTank export to %s", destination)
    return destination


def download_benign_list(destination: Path = BENIGN_RAW_PATH) -> Path:
    """Download the UNB CIC URL-2016 benign URL list."""
    download_file(BENIGN_DOWNLOAD_URL, destination)
    logger.info("Saved benign URL list to %s", destination)
    return destination


def sample_balanced_dataset(
    phishing_df: pd.DataFrame,
    benign_df: pd.DataFrame,
    *,
    max_per_class: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample up to ``max_per_class`` URLs from each class and merge."""
    trusted_df = load_trusted_legitimate_urls()
    attack_df = load_attack_pattern_urls()
    reserved_benign = len(trusted_df)
    reserved_phishing = len(attack_df)

    phishing_quota = max(max_per_class - reserved_phishing, 0)
    phishing_sample = phishing_df.sample(
        n=min(phishing_quota, len(phishing_df)),
        random_state=random_state,
    )
    phishing_merged = pd.concat([attack_df, phishing_sample], ignore_index=True)

    # Always include trusted apex-domain URLs; fill remaining benign quota from UNB.
    benign_quota = max(max_per_class - reserved_benign, 0)
    benign_sample = benign_df.sample(
        n=min(benign_quota, len(benign_df)),
        random_state=random_state,
    )
    benign_merged = pd.concat([trusted_df, benign_sample], ignore_index=True)

    return pd.concat([benign_merged, phishing_merged], ignore_index=True)


def build_training_dataset(
    *,
    output_path: Path = DEFAULT_DATA_PATH,
    max_per_class: int = 2500,
    random_state: int = 42,
    download: bool = True,
) -> pd.DataFrame:
    """
    Build the merged training CSV from PhishTank and UNB benign sources.

    Writes:
        - data/phishtank_online_valid.csv (raw PhishTank export)
        - data/unb_benign_urls.csv (raw benign list)
        - data/phishing_urls.csv (merged url,label training file)
    """
    if download or not PHISHTANK_RAW_PATH.exists():
        download_phishtank_export(PHISHTANK_RAW_PATH)
    if download or not BENIGN_RAW_PATH.exists():
        download_benign_list(BENIGN_RAW_PATH)

    phishing_df = load_phishtank_urls(PHISHTANK_RAW_PATH)
    benign_df = load_benign_url_list(BENIGN_RAW_PATH)

    logger.info("PhishTank URLs loaded: %d", len(phishing_df))
    logger.info("Benign URLs loaded: %d", len(benign_df))

    merged = sample_balanced_dataset(
        phishing_df,
        benign_df,
        max_per_class=max_per_class,
        random_state=random_state,
    )
    cleaned = clean_dataset(merged)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    logger.info("Wrote %d labeled URLs to %s", len(cleaned), output_path)

    metadata = get_dataset_metadata(cleaned)
    log_dataset_metadata(metadata)
    return cleaned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build phishing_urls.csv from PhishTank and UNB benign sources."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--max-per-class", type=int, default=2500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Use existing raw files in data/ instead of downloading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_training_dataset(
        output_path=args.output,
        max_per_class=args.max_per_class,
        random_state=args.random_state,
        download=not args.no_download,
    )


if __name__ == "__main__":
    main()
