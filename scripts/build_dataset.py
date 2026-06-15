#!/usr/bin/env python3
"""Build the training dataset from PhishTank and/or OpenPhish public feeds."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ml.phishtank_loader import (
    DEFAULT_OUTPUT_PATH,
    PHISHTANK_EXPORT_PATH,
    build_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build phishing_urls.csv from PhishTank and OpenPhish public feeds."
    )
    parser.add_argument(
        "--phishtank-csv",
        type=Path,
        default=PHISHTANK_EXPORT_PATH,
        help="Path to a PhishTank database export CSV (optional).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for the merged labeled dataset.",
    )
    parser.add_argument(
        "--openphish-limit",
        type=int,
        default=150,
        help="Maximum number of URLs to fetch from OpenPhish.",
    )
    parser.add_argument(
        "--no-openphish",
        action="store_true",
        help="Skip live OpenPhish fetch (PhishTank export only).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phishtank_path = args.phishtank_csv if args.phishtank_csv.exists() else None
    build_dataset(
        phishtank_csv=phishtank_path,
        openphish_limit=args.openphish_limit,
        output_path=args.output,
        use_openphish=not args.no_openphish,
    )


if __name__ == "__main__":
    main()
