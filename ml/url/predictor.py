"""CPU-friendly, offline URL scoring and SHAP-backed explanations."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import joblib
import numpy as np
from rapidfuzz.fuzz import ratio

from ml.url.features import (
    BRANDS,
    FEATURE_NAMES,
    SHORTENERS,
    URLFeatureExtractor,
    normalize_url,
)

ALLOWLIST = frozenset(
    {
        "google.com",
        "microsoft.com",
        "apple.com",
        "amazon.com",
        "paypal.com",
        "wikipedia.org",
        "github.com",
        "mozilla.org",
        "cloudflare.com",
        "youtube.com",
    }
)
FACTOR_LABELS = {
    "url_length": "Unusually long URL",
    "hostname_length": "Unusually long hostname",
    "path_depth": "Deep path structure",
    "subdomain_count": "Unusually many subdomains",
    "digit_count": "Many digits in URL",
    "digit_ratio": "High digit ratio",
    "special_char_count": "Many special characters",
    "dot_count": "Many hostname or URL separators",
    "hyphen_count": "Many hyphens",
    "underscore_count": "Underscores in URL",
    "at_count": "Contains @, which can obscure the destination",
    "double_slash_count": "Extra slash sequences",
    "entropy": "High character variety",
    "host_is_ip": "Uses an IP address instead of a domain",
    "punycode_host": "Uses a punycode hostname",
    "unicode_host": "Contains Unicode hostname characters",
    "https": "Uses HTTPS (a transport signal, not proof of trust)",
    "shortener": "Uses a URL shortener",
    "keyword_hits": "Contains login- or account-related keywords",
    "risky_tld": "Uses a higher-risk top-level domain",
    "brand_subdomain": "Brand name appears in a subdomain",
    "port_present": "Uses a non-default port",
    "query_parameter_count": "Many query parameters",
    "query_length": "Long query string",
    "fragment_present": "Contains a fragment identifier",
}


class URLPredictor:
    """Load a trained artifact once and score URLs without network access."""

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        path = (
            Path(artifact_path)
            if artifact_path
            else Path(__file__).parent / "artifacts/url_detector.joblib"
        )
        if not path.exists():
            raise FileNotFoundError(f"URL model artifact not found: {path}")
        self.artifact: dict[str, Any] = joblib.load(path)
        self.extractor = URLFeatureExtractor()
        self._shap_explainer: Any = None
        self._shap_error: str | None = None
        try:
            import shap

            model = self.artifact["model"]
            background = self.artifact["background"]
            if hasattr(model, "named_steps"):
                estimator = model.named_steps["logisticregression"]
                scaler = model.named_steps["standardscaler"]
                self._shap_explainer = (
                    "linear",
                    shap.LinearExplainer(estimator, scaler.transform(background)),
                )
            else:
                self._shap_explainer = (
                    "tree",
                    shap.TreeExplainer(
                        model,
                        data=background,
                        feature_perturbation="interventional",
                        model_output="probability",
                    ),
                )
        except (
            Exception
        ) as exc:  # Explanation falls back to transparent lexical factors.
            self._shap_error = str(exc)

    def _shap_values(self, features: Any) -> np.ndarray | None:
        if self._shap_explainer is None:
            return None
        kind, explainer = self._shap_explainer
        values = features
        if kind == "linear":
            values = (
                self.artifact["model"].named_steps["standardscaler"].transform(features)
            )
        try:
            result = np.asarray(explainer.shap_values(values))
            if result.ndim == 3:
                result = result[0, :, -1]
            elif result.ndim == 2:
                result = result[0]
            return result.astype(float)
        except Exception as exc:
            self._shap_error = str(exc)
            return None

    @staticmethod
    def _host_flags(host: str) -> tuple[bool, bool, str | None]:
        host = host.lower().strip(".")
        try:
            ipaddress.ip_address(host.strip("[]"))
            return False, False, None
        except ValueError:
            pass
        allow = any(
            host == domain or host.endswith("." + domain) for domain in ALLOWLIST
        )
        labels = host.split(".")
        candidate = labels[-2] if len(labels) > 1 else labels[0]
        closest = None
        best = 0.0
        for brand in BRANDS:
            score = ratio(candidate, brand) / 100.0
            if score > best:
                best, closest = score, brand
        lookalike = bool(
            closest and candidate != closest and best >= 0.82 and len(candidate) >= 4
        )
        return allow, lookalike, closest if lookalike else None

    def predict(self, url: Any) -> dict[str, Any]:
        """Return a probabilistic assessment and readable evidence for an URL."""
        normalized, warnings = normalize_url(url)
        features = self.extractor.transform([normalized])
        model = self.artifact["model"]
        raw_probability = float(model.predict_proba(features)[0, 1])
        probability = float(
            np.clip(self.artifact["calibrator"].predict([raw_probability])[0], 0.0, 1.0)
        )
        parsed = urlsplit(normalized)
        host = parsed.hostname or ""
        allowlisted, lookalike, brand = self._host_flags(host)
        if allowlisted:
            warnings.append(
                "Hostname matches a small offline allowlist heuristic; this does not guarantee safety."
            )
        if lookalike:
            warnings.append(
                f"Hostname resembles the brand name {brand!r}; this is an offline edit-distance heuristic."
            )
        if not host:
            warnings.append(
                "Risk indicators could not be assessed because the hostname is missing."
            )
        contributions = self._shap_values(features)
        factors: list[dict[str, Any]] = []
        if contributions is not None:
            ranked = sorted(
                enumerate(contributions), key=lambda item: abs(item[1]), reverse=True
            )
            for index, contribution in ranked:
                name = FEATURE_NAMES[index]
                magnitude = abs(float(contribution))
                if magnitude < 0.001:
                    continue
                direction = "raises" if contribution > 0 else "lowers"
                factors.append(
                    {
                        "type": name,
                        "text": FACTOR_LABELS[name],
                        "direction": direction,
                        "contribution": float(contribution),
                        "reason": f"Model evidence {direction} the phishing score.",
                    }
                )
                if len(factors) == 5:
                    break
        else:
            row = features.iloc[0].to_dict()
            fallback = []
            for name, value in row.items():
                if value > 0 and name not in {"https", "fragment_present"}:
                    fallback.append(
                        {
                            "type": name,
                            "text": FACTOR_LABELS[name],
                            "direction": "indicator",
                            "reason": "A lexical or structural risk indicator was present.",
                        }
                    )
            factors = fallback[:5]
            warnings.append(
                "SHAP attribution was unavailable for this prediction; factors list observed lexical indicators."
            )
        if lookalike:
            factors.insert(
                0,
                {
                    "type": "lookalike_brand",
                    "text": f"Hostname resembles {brand}",
                    "direction": "indicator",
                    "reason": "Offline edit-distance comparison against a small popular-brand list.",
                },
            )
        score = probability * 100
        risk_level = (
            "Very Low"
            if score < 10
            else "Low"
            if score < 30
            else "Moderate"
            if score < 60
            else "High"
            if score < 85
            else "Very High"
        )
        warnings.append(
            "Assessment found URL risk indicators; it is probabilistic and does not prove that the URL is malicious or safe."
        )
        if parsed.hostname and parsed.hostname in SHORTENERS:
            warnings.append(
                "Shortened links hide their final destination; verify it through a trusted channel before opening."
            )
        return {
            "phishing_probability": probability,
            "risk_level": risk_level,
            "factors": factors,
            "normalized_url": normalized,
            "warnings": warnings,
            "risk_score": round(score, 2),
            "allowlist_heuristic_match": allowlisted,
            "model": self.artifact["model_name"],
        }
