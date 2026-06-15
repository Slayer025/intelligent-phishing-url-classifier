"""Supplemental phishing URL patterns underrepresented in PhishTank samples."""

from __future__ import annotations

import pandas as pd

from ml.dataset_loader import LABEL_PHISHING

# Structural attack patterns the model must learn. PhishTank skews toward hosted
# page URLs; short obfuscation patterns (@, IP hosts, brand-hyphen TLD combos)
# need explicit coverage.
ATTACK_PATTERN_URLS: tuple[str, ...] = (
  # Userinfo / @ obfuscation (browser shows left side, connects to right)
    "http://google.com@evil.com/login",
    "http://www.google.com@evil.com/login",
    "https://google.com@evil.com/login",
    "http://paypal.com@malicious.ru/verify",
    "http://amazon.com@phish.xyz/account",
    "http://microsoft.com@attacker.net/update",
    "http://apple.com@fake-apple.com/signin",
    "http://facebook.com@scam.cc/secure",
    "http://github.com@evil.org/auth",
    "http://netflix.com@billing-fraud.ws/login",
    "http://chase.com@secure-bank.tk/verify",
    "http://wellsfargo.com@account-check.ml/login",
    # IPv4 host phishing
    "http://192.168.1.100/login",
    "http://192.168.0.1/secure",
    "http://10.0.0.1/bank",
    "http://172.16.0.1/account",
    "http://127.0.0.1/admin",
    "https://192.168.1.50/verify",
    # Suspicious TLD + brand impersonation
    "http://paypal-login-secure-update.tk",
    "http://apple-id-verify.ga",
    "http://microsoft-account-update.ml",
    "http://amazon-security-check.cf",
    "http://netflix-billing-update.gq",
    "http://google-security-alert.xyz",
    "http://facebook-login-confirm.top",
    "http://chase-online-banking.ml",
    "http://wellsfargo-account-alert.tk",
    # Short suspicious HTTPS links (overlap with legitimate short URLs)
    "https://secure-login-verify.tk",
    "https://account-update-now.ml",
    "https://bank-alert-check.ga",
)


def load_attack_pattern_urls() -> pd.DataFrame:
    """Return supplemental labeled phishing attack-pattern URLs."""
    return pd.DataFrame(
        {
            "url": list(ATTACK_PATTERN_URLS),
            "label": LABEL_PHISHING,
        }
    )
