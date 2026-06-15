"""Curated legitimate apex-domain URLs for training coverage."""

from __future__ import annotations

import pandas as pd

from ml.dataset_loader import LABEL_LEGITIMATE

# Well-known legitimate registrable domains. PhishTank frequently abuses
# Google Sites/Docs subdomains, but apex domains like google.com itself are
# legitimate. The UNB benign list contains almost exclusively long article URLs
# and lacks short apex-domain examples, which causes models to treat short
# HTTPS URLs as phishing.
# Registrable apex domains used for the ``is_trusted_apex_domain`` feature.
# Subdomain hosts (e.g. docs.google.com) are intentionally excluded.
TRUSTED_REGISTRABLE_DOMAINS: frozenset[str] = frozenset({
    "google.com",
    "amazon.com",
    "github.com",
    "microsoft.com",
    "stackoverflow.com",
    "apple.com",
    "facebook.com",
    "twitter.com",
    "linkedin.com",
    "wikipedia.org",
    "youtube.com",
    "netflix.com",
    "paypal.com",
    "ebay.com",
    "reddit.com",
    "instagram.com",
    "cloudflare.com",
    "mozilla.org",
    "python.org",
    "w3.org",
    "bing.com",
    "yahoo.com",
    "office.com",
    "adobe.com",
    "dropbox.com",
    "slack.com",
    "zoom.us",
    "stripe.com",
    "salesforce.com",
    "oracle.com",
    "ibm.com",
    "intel.com",
    "nvidia.com",
    "spotify.com",
    "tiktok.com",
    "whatsapp.com",
    "wordpress.com",
    "medium.com",
    "cnn.com",
    "bbc.com",
    "nytimes.com",
    "washingtonpost.com",
    "reuters.com",
    "espn.com",
    "weather.com",
    "booking.com",
    "airbnb.com",
    "uber.com",
    "lyft.com",
    "shopify.com",
    "etsy.com",
    "target.com",
    "walmart.com",
    "costco.com",
    "bestbuy.com",
    "homedepot.com",
    "chase.com",
    "wellsfargo.com",
    "bankofamerica.com",
    "americanexpress.com",
    "citi.com",
    "docker.com",
    "kubernetes.io",
    "gitlab.com",
    "bitbucket.org",
    "npmjs.com",
    "pypi.org",
    "ubuntu.com",
    "debian.org",
    "apache.org",
    "nginx.com",
})

# Domains used to synthesize legitimate training URL variants (may include subdomains).
TRUSTED_DOMAINS: tuple[str, ...] = tuple(TRUSTED_REGISTRABLE_DOMAINS) + (
    "cloud.google.com",
    "aws.amazon.com",
    "azure.microsoft.com",
    "developer.mozilla.org",
    "docs.python.org",
    "support.microsoft.com",
    "mail.google.com",
    "drive.google.com",
    "accounts.google.com",
)

# Benign path suffixes that keep the URL clearly legitimate while varying length.
_TRUSTED_PATH_SUFFIXES: tuple[str, ...] = ("", "/", "/home", "/index.html", "/en")


def build_trusted_legitimate_urls() -> list[str]:
    """
    Build HTTPS-first apex and www variants for trusted domains.

    Covers the feature space of short legitimate URLs that the UNB benign list
    does not include (e.g. ``https://google.com``, ``https://stackoverflow.com``).

    HTTP variants are included for a subset of core domains only so the model
    does not overfit ``uses_https=0`` as a strong legitimate signal.
    """
    urls: list[str] = []
    seen: set[str] = set()

    core_http_domains = {
        "google.com",
        "amazon.com",
        "github.com",
        "microsoft.com",
        "stackoverflow.com",
        "paypal.com",
        "apple.com",
        "facebook.com",
    }

    for domain in TRUSTED_DOMAINS:
        hosts = (domain, f"www.{domain}") if not domain.startswith("www.") else (domain,)
        schemes = ("https",) if domain not in core_http_domains else ("https", "http")
        for host in hosts:
            for scheme in schemes:
                for path in _TRUSTED_PATH_SUFFIXES:
                    url = f"{scheme}://{host}{path}"
                    if url not in seen:
                        seen.add(url)
                        urls.append(url)

    return urls


def load_trusted_legitimate_urls() -> pd.DataFrame:
    """Return trusted legitimate URLs as a labeled DataFrame."""
    return pd.DataFrame(
        {
            "url": build_trusted_legitimate_urls(),
            "label": LABEL_LEGITIMATE,
        }
    )
