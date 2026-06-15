"""URL feature extraction for phishing classification."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, TypedDict
from urllib.parse import parse_qs, urlparse

import numpy as np

# Prefer a project-local tldextract cache for reproducibility in dev/CI.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TLD_CACHE_DIR = _PROJECT_ROOT / ".cache" / "tldextract"
if "TLDEXTRACT_CACHE" not in os.environ:
    _TLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TLDEXTRACT_CACHE"] = str(_TLD_CACHE_DIR)

import tldextract

from ml.trusted_urls import TRUSTED_REGISTRABLE_DOMAINS

# IPv4 pattern used to detect IP-based hostnames (e.g. http://192.168.1.1/path).
_IPV4_HOST_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

# TLDs frequently abused in phishing campaigns (low trust).
SUSPICIOUS_TLDS: frozenset[str] = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link",
    "country", "stream", "download", "racing", "party", "bid", "loan",
    "men", "win", "review", "faith", "date", "science", "cricket",
})

# Ordered feature names for vectorized ML pipelines.
FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "domain_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "num_slashes",
    "num_query_params",
    "has_at_symbol",
    "has_ip_address",
    "uses_https",
    "subdomain_depth",
    "tld_length",
    "tld_trust_score",
    "is_obfuscated_host",
    "is_trusted_apex_domain",
)


class URLFeatures(TypedDict):
    """Numeric feature dictionary returned by ``extract_url_features``."""

    url_length: int
    domain_length: int
    num_dots: int
    num_hyphens: int
    num_digits: int
    num_slashes: int
    num_query_params: int
    has_at_symbol: int
    has_ip_address: int
    uses_https: int
    subdomain_depth: int
    tld_length: int
    tld_trust_score: int
    is_obfuscated_host: int
    is_trusted_apex_domain: int


class InvalidURLError(ValueError):
    """Raised when a URL cannot be parsed into features."""


def validate_url(url: str) -> str:
    """
    Validate and normalize user input before feature extraction.

    Args:
        url: Raw URL string.

    Returns:
        Stripped URL string.

    Raises:
        InvalidURLError: If ``url`` is not a non-empty string.
        TypeError: If ``url`` is not a string.
    """
    if not isinstance(url, str):
        raise TypeError(f"url must be a string, got {type(url).__name__}")

    normalized = url.strip()
    if not normalized:
        raise InvalidURLError("url must not be empty")

    if len(normalized) > 2048:
        raise InvalidURLError("url exceeds maximum supported length of 2048 characters")

    return normalized


def normalize_url(url: str) -> str:
    """
    Ensure the URL has a scheme so ``urlparse`` and ``tldextract`` behave consistently.

    URLs without a scheme default to ``http://``.
    """
    cleaned = validate_url(url)
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    return f"http://{cleaned}"


def _looks_like_ipv4_host(hostname: str) -> bool:
    """Return True when ``hostname`` matches a dotted IPv4 address."""
    if not hostname or not _IPV4_HOST_PATTERN.match(hostname):
        return False

    octets = hostname.split(".")
    return all(0 <= int(octet) <= 255 for octet in octets)


def _registered_domain_length(extracted: tldextract.ExtractResult) -> int:
    """Length of the registrable domain (domain + public suffix)."""
    registered_domain = extracted.top_domain_under_public_suffix
    return len(registered_domain) if registered_domain else 0


def _subdomain_depth(extracted: tldextract.ExtractResult) -> int:
    """Count subdomain labels (``a.b.example.com`` -> 2)."""
    if not extracted.subdomain:
        return 0
    return len([part for part in extracted.subdomain.split(".") if part])


def _count_query_parameters(query: str) -> int:
    """Count distinct query parameter keys in the query string."""
    if not query:
        return 0
    return len(parse_qs(query, keep_blank_values=True))


def _tld_trust_score(suffix: str) -> int:
    """
    TLD trustworthiness score for ML.

    Returns ``0`` for commonly trusted TLDs and ``1`` for suspicious TLDs.
    Larger values indicate lower trust (higher phishing risk).
    """
    if not suffix:
        return 1

    tld = suffix.split(".")[-1].lower()
    return 1 if tld in SUSPICIOUS_TLDS else 0


def _is_obfuscated_host(url: str, hostname: str) -> int:
    """Return ``1`` when the URL hides the real host via ``@`` or an IPv4 hostname."""
    return int("@" in url or _looks_like_ipv4_host(hostname))


def _is_trusted_apex_domain(extracted: tldextract.ExtractResult) -> int:
    """
    Return ``1`` for bare apex domains on a curated legitimate allowlist.

    Subdomains (e.g. ``docs.google.com``) return ``0`` so abused hosted pages
  remain classifiable as phishing.
    """
    if extracted.subdomain:
        return 0

    registered_domain = extracted.top_domain_under_public_suffix
    if not registered_domain:
        return 0

    return int(registered_domain.lower() in TRUSTED_REGISTRABLE_DOMAINS)


def extract_url_features(
    url: str,
    *,
    tld_extractor: Callable[[str], tldextract.ExtractResult] | None = None,
) -> URLFeatures:
    """
    Extract numeric URL features suitable for machine learning.

    Features:
        - ``url_length``: Total character length of the normalized URL
        - ``domain_length``: Length of the registrable domain (via tldextract)
        - ``num_dots``: Count of ``.`` characters in the URL
        - ``num_hyphens``: Count of ``-`` characters in the URL
        - ``num_digits``: Count of digit characters in the URL
        - ``num_slashes``: Count of ``/`` characters in the URL
        - ``num_query_params``: Number of distinct query parameter keys
        - ``has_at_symbol``: ``1`` if ``@`` is present, else ``0``
        - ``has_ip_address``: ``1`` if hostname is an IPv4 address, else ``0``
        - ``uses_https``: ``1`` if scheme is HTTPS, else ``0``
        - ``subdomain_depth``: Number of subdomain labels
        - ``tld_length``: Character length of the TLD/public suffix from tldextract
        - ``tld_trust_score``: ``1`` if TLD is in suspicious blocklist, else ``0``
        - ``is_obfuscated_host``: ``1`` if URL uses ``@`` cloaking or an IPv4 host
        - ``is_trusted_apex_domain``: ``1`` for allowlisted bare apex domains only

    Args:
        url: Raw URL string (with or without scheme).
        tld_extractor: Optional injectable extractor for unit tests.

    Returns:
        Dictionary of numeric features keyed by ``FEATURE_NAMES``.

    Raises:
        TypeError: If ``url`` is not a string.
        InvalidURLError: If ``url`` is empty or too long.

    Example:
        >>> features = extract_url_features("https://login.example.com/path?q=1")
        >>> features["uses_https"]
        1
        >>> features["num_query_params"]
        1
    """
    normalized_url = normalize_url(url)
    parsed = urlparse(normalized_url)
    hostname = parsed.hostname or ""

    extract = tld_extractor or tldextract.extract
    try:
        extracted = extract(normalized_url)
    except Exception as exc:
        raise InvalidURLError(f"Failed to parse URL with tldextract: {exc}") from exc

    suffix = extracted.suffix or ""

    return URLFeatures(
        url_length=len(normalized_url),
        domain_length=_registered_domain_length(extracted),
        num_dots=normalized_url.count("."),
        num_hyphens=normalized_url.count("-"),
        num_digits=sum(character.isdigit() for character in normalized_url),
        num_slashes=normalized_url.count("/"),
        num_query_params=_count_query_parameters(parsed.query),
        has_at_symbol=int("@" in normalized_url),
        has_ip_address=int(_looks_like_ipv4_host(hostname)),
        uses_https=int(parsed.scheme == "https"),
        subdomain_depth=_subdomain_depth(extracted),
        tld_length=len(suffix),
        tld_trust_score=_tld_trust_score(suffix),
        is_obfuscated_host=_is_obfuscated_host(normalized_url, hostname),
        is_trusted_apex_domain=_is_trusted_apex_domain(extracted),
    )


def features_to_vector(features: URLFeatures | dict[str, int]) -> np.ndarray:
    """Convert a feature dictionary into a 1-D numpy vector in ``FEATURE_NAMES`` order."""
    try:
        values = [float(features[name]) for name in FEATURE_NAMES]
    except KeyError as exc:
        missing_key = exc.args[0]
        raise InvalidURLError(f"Missing feature key: {missing_key}") from exc

    return np.array(values, dtype=np.float64)


def extract_features(url: str) -> np.ndarray:
    """
    Extract a fixed-length numeric feature vector from a URL.

    This is a thin wrapper around ``extract_url_features`` for ML pipelines.

    Returns:
        1-D numpy array of shape ``(len(FEATURE_NAMES),)``.
    """
    return features_to_vector(extract_url_features(url))


def extract_features_batch(urls: list[str]) -> np.ndarray:
    """
    Extract features for multiple URLs.

    Returns:
        2-D numpy array of shape ``(n_samples, n_features)``.
    """
    if not isinstance(urls, list):
        raise TypeError(f"urls must be a list, got {type(urls).__name__}")

    if not urls:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

    return np.vstack([extract_features(url) for url in urls])


def example_usage() -> None:
    """Demonstrate feature extraction on sample URLs."""
    samples = [
        "https://www.google.com/search?q=python",
        "http://192.168.0.1/bank-login?user=1&token=2",
        "https://secure-login@evil.example.co.uk/verify",
    ]

    for sample in samples:
        features = extract_url_features(sample)
        vector = features_to_vector(features)
        print(f"URL: {sample}")
        print(f"  Features: {features}")
        print(f"  Vector:   {vector}")
        print()


if __name__ == "__main__":
    example_usage()
