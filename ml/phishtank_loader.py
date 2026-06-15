"""Load and merge public phishing URL feeds (PhishTank, OpenPhish)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from ml.dataset_loader import LABEL_LEGITIMATE, LABEL_PHISHING, clean_dataset

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "phishing_urls.csv"
PHISHTANK_EXPORT_PATH = PROJECT_ROOT / "data" / "phishtank_export.csv"
OPENPHISH_FEED_URL = "https://openphish.com/feed.txt"

# Well-known legitimate domains used to bootstrap the benign class.
DEFAULT_LEGITIMATE_URLS: tuple[str, ...] = (
    "https://www.google.com/",
    "https://www.microsoft.com/",
    "https://www.apple.com/",
    "https://www.amazon.com/",
    "https://github.com/",
    "https://www.wikipedia.org/",
    "https://www.python.org/",
    "https://stackoverflow.com/",
    "https://www.bbc.com/",
    "https://www.nytimes.com/",
    "https://www.linkedin.com/",
    "https://www.reddit.com/",
    "https://fastapi.tiangolo.com/",
    "https://scikit-learn.org/",
    "https://pypi.org/",
)


def load_phishtank_export(csv_path: Path | str) -> pd.DataFrame:
    """
    Load a PhishTank database export CSV.

    PhishTank exports commonly include a ``url`` column. All rows are labeled phishing.
    See: https://www.phishtank.com/developer_info.php
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"PhishTank export not found at {path}")

    df = pd.read_csv(path)
    url_column = _resolve_url_column(df.columns)
    urls = df[url_column].astype(str).str.strip()
    return pd.DataFrame({"url": urls, "label": LABEL_PHISHING})


def fetch_openphish_urls(feed_url: str = OPENPHISH_FEED_URL, limit: int = 200) -> list[str]:
    """
    Fetch live phishing URLs from the OpenPhish text feed.

    OpenPhish publishes one URL per line in a public feed.
    """
    logger.info("Fetching OpenPhish feed from %s", feed_url)
    with urlopen(feed_url, timeout=30) as response:
        content = response.read().decode("utf-8", errors="ignore")

    urls = [line.strip() for line in content.splitlines() if line.strip().startswith("http")]
    logger.info("Fetched %d phishing URL(s) from OpenPhish.", len(urls))
    return urls[:limit]


def _resolve_url_column(columns: pd.Index) -> str:
    """Resolve the URL column name from PhishTank/OpenPhish-style exports."""
    lowered = {column.lower(): column for column in columns}
    for candidate in ("url", "link", "phish_url", "phishing_url"):
        if candidate in lowered:
            return lowered[candidate]
    raise ValueError(
        f"Could not find a URL column in export. Available columns: {list(columns)}"
    )


def build_dataset(
    *,
    phishtank_csv: Path | str | None = None,
    openphish_limit: int = 150,
    legitimate_urls: list[str] | None = None,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    use_openphish: bool = True,
) -> pd.DataFrame:
    """
    Build a combined training dataset from public phishing feeds and legitimate URLs.

    Priority for phishing URLs:
        1. Local PhishTank export (if provided and exists)
        2. Live OpenPhish feed (if enabled)
    """
    frames: list[pd.DataFrame] = []

    if phishtank_csv and Path(phishtank_csv).exists():
        frames.append(load_phishtank_export(phishtank_csv))
        logger.info("Loaded PhishTank export from %s", phishtank_csv)

    if use_openphish:
        try:
            openphish_urls = fetch_openphish_urls(limit=openphish_limit)
            if openphish_urls:
                frames.append(
                    pd.DataFrame({"url": openphish_urls, "label": LABEL_PHISHING})
                )
        except Exception as exc:
            logger.warning("OpenPhish fetch failed: %s", exc)

    if not frames:
        raise RuntimeError(
            "No phishing URLs loaded. Provide a PhishTank export or enable OpenPhish."
        )

    phishing_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["url"])

    legit_urls = legitimate_urls or list(DEFAULT_LEGITIMATE_URLS)
    legitimate_df = pd.DataFrame({"url": legit_urls, "label": LABEL_LEGITIMATE})

    combined = pd.concat([legitimate_df, phishing_df], ignore_index=True)
    cleaned = clean_dataset(combined)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output, index=False, quoting=csv.QUOTE_MINIMAL)
    logger.info("Saved %d labeled URLs to %s", len(cleaned), output)
    return cleaned
