"""Offline lexical and structural URL feature extraction."""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SHORTENERS = frozenset(
    {
        "bit.ly",
        "t.co",
        "tinyurl.com",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rebrand.ly",
        "cutt.ly",
        "tiny.cc",
    }
)
RISKY_TLDS = frozenset(
    {
        "zip",
        "mov",
        "top",
        "click",
        "loan",
        "work",
        "support",
        "country",
        "stream",
        "gq",
        "tk",
        "ml",
        "cf",
    }
)
KEYWORDS = (
    "login",
    "log-in",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "secure",
    "account",
    "update",
    "bank",
    "wallet",
    "password",
    "confirm",
    "billing",
    "payment",
    "invoice",
    "authenticate",
    "unlock",
    "suspended",
)
BRANDS = (
    "paypal",
    "google",
    "apple",
    "amazon",
    "microsoft",
    "netflix",
    "facebook",
    "whatsapp",
    "instagram",
    "bankofamerica",
    "wellsfargo",
    "chase",
    "fedex",
    "dhl",
)
FEATURE_NAMES = (
    "url_length",
    "hostname_length",
    "path_depth",
    "subdomain_count",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "at_count",
    "double_slash_count",
    "entropy",
    "host_is_ip",
    "punycode_host",
    "unicode_host",
    "https",
    "shortener",
    "keyword_hits",
    "risky_tld",
    "brand_subdomain",
    "port_present",
    "query_parameter_count",
    "query_length",
    "fragment_present",
)


def normalize_url(value: Any) -> tuple[str, list[str]]:
    """Normalize an untrusted URL without DNS or other network access."""
    warnings: list[str] = []
    if not isinstance(value, str) or not value.strip():
        return "", ["No URL was provided."]
    raw = value.strip()
    if len(raw) > 20_000:
        raw = raw[:20_000]
        warnings.append("Input was very long and was truncated for analysis.")
    raw = raw.replace("\x00", "")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "https://" + raw
        warnings.append("No scheme was supplied; HTTPS was assumed for parsing only.")
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname or ""
        if not host:
            warnings.append("The URL does not contain a usable hostname.")
            return raw, warnings
        try:
            ascii_host = host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            ascii_host = host.lower()
            warnings.append("Hostname could not be fully normalized with IDNA.")
        userinfo = ""
        if "@" in parsed.netloc:
            userinfo = parsed.netloc.rsplit("@", 1)[0] + "@"
        netloc = userinfo + ascii_host
        try:
            if parsed.port is not None:
                netloc += f":{parsed.port}"
        except ValueError:
            warnings.append("The URL contains an invalid port.")
        normalized = parsed._replace(netloc=netloc).geturl()
        return normalized, warnings
    except (ValueError, UnicodeError):
        return raw, warnings + ["The URL could not be parsed reliably."]


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    return -sum(
        (count / len(text)) * math.log2(count / len(text)) for count in counts.values()
    )


def extract_one(value: Any) -> dict[str, float]:
    """Extract numeric lexical/structural features from one URL string."""
    raw_value = value if isinstance(value, str) else ""
    normalized, _ = normalize_url(value)
    parsed = urlsplit(normalized)
    raw_for_parse = raw_value.strip()
    if raw_for_parse and "://" not in raw_for_parse:
        raw_for_parse = "https://" + raw_for_parse
    try:
        raw_host = urlsplit(raw_for_parse).hostname or ""
    except ValueError:
        raw_host = ""
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    lower = normalized.lower()
    labels = host.split(".") if host else []
    tld = labels[-1] if labels else ""
    digit_count = sum(char.isdigit() for char in normalized)
    special = sum(not char.isalnum() for char in normalized)
    try:
        ipaddress.ip_address(host.strip("[]"))
        is_ip = 1.0
    except ValueError:
        is_ip = 0.0
    query_count = (
        sum(bool(part) for part in parsed.query.split("&")) if parsed.query else 0
    )
    try:
        port_present = parsed.port is not None
    except ValueError:
        port_present = True
    brand_in_subdomain = any(brand in labels[:-2] for brand in BRANDS)
    return {
        "url_length": float(len(normalized)),
        "hostname_length": float(len(host)),
        "path_depth": float(len([p for p in path.split("/") if p])),
        "subdomain_count": float(max(0, len(labels) - 2)),
        "digit_count": float(digit_count),
        "digit_ratio": float(digit_count / max(1, len(normalized))),
        "special_char_count": float(special),
        "dot_count": float(normalized.count(".")),
        "hyphen_count": float(normalized.count("-")),
        "underscore_count": float(normalized.count("_")),
        "at_count": float(normalized.count("@")),
        "double_slash_count": float((parsed.path or "").count("//")),
        "entropy": float(_entropy(normalized)),
        "host_is_ip": is_ip,
        "punycode_host": float("xn--" in host),
        "unicode_host": float(any(ord(char) > 127 for char in raw_host)),
        "https": float(parsed.scheme.lower() == "https"),
        "shortener": float(host in SHORTENERS),
        "keyword_hits": float(sum(keyword in lower for keyword in KEYWORDS)),
        "risky_tld": float(tld in RISKY_TLDS),
        "brand_subdomain": float(brand_in_subdomain),
        "port_present": float(port_present),
        "query_parameter_count": float(query_count),
        "query_length": float(len(parsed.query)),
        "fragment_present": float(bool(parsed.fragment)),
    }


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer returning fixed-order numeric URL features."""

    def fit(self, X: Any, y: Any = None) -> URLFeatureExtractor:
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        values = list(X) if not isinstance(X, pd.Series) else X.tolist()
        return pd.DataFrame(
            [extract_one(value) for value in values], columns=FEATURE_NAMES
        ).fillna(0.0)

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        return list(FEATURE_NAMES)
