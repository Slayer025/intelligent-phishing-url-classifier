"""Email and text analysis for phishing detection."""

from __future__ import annotations

import re
from typing import TypedDict

from bs4 import BeautifulSoup

# Common phishing/social-engineering terms used in email and text NLP features.
PHISHING_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "verify",
    "suspend",
    "password",
    "login",
    "account",
    "click here",
    "confirm",
    "security alert",
    "unusual activity",
    "wire transfer",
    "invoice",
    "limited time",
    "act now",
    "bank",
    "paypal",
    "credential",
)

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    flags=re.IGNORECASE,
)


class TextFeatures(TypedDict):
    """NLP-style features extracted from email or plain text."""

    text_length: int
    word_count: int
    uppercase_ratio: float
    exclamation_count: int
    phishing_keyword_count: int
    url_count: int
    html_link_count: int


class InvalidTextError(ValueError):
    """Raised when text/email input is invalid."""


def validate_text(text: str) -> str:
    """Validate non-empty text input."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")

    cleaned = text.strip()
    if not cleaned:
        raise InvalidTextError("text must not be empty")

    if len(cleaned) > 50_000:
        raise InvalidTextError("text exceeds maximum supported length of 50000 characters")

    return cleaned


def html_to_text(html: str) -> str:
    """Convert HTML email content to plain text using BeautifulSoup."""
    soup = BeautifulSoup(html, "lxml")
    for element in soup(["script", "style", "head", "meta", "noscript"]):
        element.decompose()
    return soup.get_text(separator=" ", strip=True)


def extract_urls_from_html(html: str) -> list[str]:
    """Extract URLs from HTML anchors, images, and embedded links."""
    soup = BeautifulSoup(html, "lxml")
    urls: list[str] = []

    for tag in soup.find_all(["a", "img", "link", "script", "form"]):
        for attribute in ("href", "src", "action"):
            value = tag.get(attribute)
            if value and isinstance(value, str):
                urls.append(value.strip())

    return urls


def extract_urls_from_text(text: str) -> list[str]:
    """
    Extract URLs from plain text or HTML content.

    Uses BeautifulSoup for HTML and regex for plain-text URL patterns.
    """
    cleaned = validate_text(text)
    urls: list[str] = []

    if "<" in cleaned and ">" in cleaned:
        urls.extend(extract_urls_from_html(cleaned))
        plain_text = html_to_text(cleaned)
    else:
        plain_text = cleaned

    for match in URL_PATTERN.findall(plain_text):
        url = match.strip().rstrip(".,);]")
        if not url.startswith(("http://", "https://")):
            url = f"http://{url}"
        urls.append(url)

    # Preserve order while removing duplicates.
    seen: set[str] = set()
    unique_urls: list[str] = []
    for url in urls:
        normalized = url.lower()
        if normalized not in seen:
            seen.add(normalized)
            unique_urls.append(url)

    return unique_urls


def extract_text_features(text: str) -> TextFeatures:
    """Extract lightweight NLP features from email or text content."""
    cleaned = validate_text(text)
    if "<" in cleaned and ">" in cleaned:
        plain_text = html_to_text(cleaned)
        html_link_count = len(BeautifulSoup(cleaned, "lxml").find_all("a"))
    else:
        plain_text = cleaned
        html_link_count = 0

    words = plain_text.split()
    alpha_chars = [char for char in plain_text if char.isalpha()]
    uppercase_ratio = (
        sum(char.isupper() for char in alpha_chars) / len(alpha_chars) if alpha_chars else 0.0
    )
    lower_text = plain_text.lower()

    return TextFeatures(
        text_length=len(plain_text),
        word_count=len(words),
        uppercase_ratio=round(uppercase_ratio, 4),
        exclamation_count=plain_text.count("!"),
        phishing_keyword_count=sum(1 for keyword in PHISHING_KEYWORDS if keyword in lower_text),
        url_count=len(extract_urls_from_text(cleaned)),
        html_link_count=html_link_count,
    )


def compute_text_risk_score(features: TextFeatures) -> int:
    """
    Rule-based text risk score (0–100) from NLP features.

    Complements the ML URL classifier for email/text submissions.
    """
    score = 0.0
    score += min(features["phishing_keyword_count"] * 12, 40)
    score += min(features["exclamation_count"] * 5, 15)
    score += min(features["url_count"] * 10, 20)
    score += min(features["html_link_count"] * 5, 15)
    score += 10 if features["uppercase_ratio"] > 0.35 else 0
    return int(min(100, round(score)))
