"""Command-line interface for phishing URL and text classification."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.predictor import (
    InvalidTextPredictionError,
    InvalidURLPredictionError,
    ModelNotLoadedError,
    PhishingPredictor,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Intelligent Phishing URL Classifier CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m app.cli url https://example.com\n"
            '  python -m app.cli text "Urgent! Verify your account at http://evil.com"\n'
            "  python -m app.cli email --file suspicious.html\n"
        ),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to phishing_model.pkl (default: model/phishing_model.pkl).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    url_parser = subparsers.add_parser("url", help="Classify a single URL")
    url_parser.add_argument("value", help="URL to classify")

    text_parser = subparsers.add_parser("text", help="Classify free-form text")
    text_parser.add_argument("value", help="Text block to analyze")

    email_parser = subparsers.add_parser("email", help="Classify email HTML or text")
    email_group = email_parser.add_mutually_exclusive_group(required=True)
    email_group.add_argument("--file", type=Path, help="Path to email HTML/text file")
    email_group.add_argument("--text", help="Inline email content")

    return parser


def print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    predictor = PhishingPredictor(model_path=args.model_path)

    try:
        predictor.load()
    except ModelNotLoadedError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        if args.command == "url":
            result = predictor.predict_url(args.value)
            print_json(dict(result))
            return 0

        if args.command == "text":
            result = predictor.predict_text(args.value, input_type="text")
            print_json(dict(result))
            return 0

        if args.command == "email":
            content = args.file.read_text(encoding="utf-8") if args.file else args.text
            result = predictor.predict_email(content)
            print_json(dict(result))
            return 0

    except (InvalidURLPredictionError, InvalidTextPredictionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
