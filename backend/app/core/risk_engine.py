"""Transparent probability fusion and user-facing safety recommendations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("risk_weights.yaml")
MODULE_KEYS = ("scam", "url", "ai_image", "manipulation")


class RiskEngine:
    """Combine only available module scores with configured weight renormalization."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG) -> None:
        with Path(config_path).open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        self.weights = {key: float(value) for key, value in config["weights"].items()}
        if set(self.weights) != set(MODULE_KEYS) or any(
            value <= 0 for value in self.weights.values()
        ):
            raise ValueError(
                "Risk weights must define all four positive module weights."
            )
        self.fusion_method = str(config.get("fusion_method", "weighted_average"))
        if self.fusion_method not in {"weighted_average", "noisy_or", "maximum"}:
            raise ValueError(
                "fusion_method must be weighted_average, noisy_or, or maximum."
            )
        self.strong_url_threshold = float(config["strong_url_threshold"])
        self.credential_floor = float(config["credential_floor"])
        self.strong_url_floor = float(config["strong_url_floor"])

    @staticmethod
    def _level(score: float) -> str:
        if score <= 20:
            return "Very Low"
        if score <= 40:
            return "Low"
        if score <= 60:
            return "Moderate"
        if score <= 80:
            return "High"
        return "Very High"

    @staticmethod
    def _signals(
        modules: dict[str, dict[str, Any]], signals: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        merged = list(signals)
        scam = modules.get("scam", {})
        for signal in scam.get("signals", []):
            if isinstance(signal, dict):
                merged.append(signal)
        screenshot = modules.get("screenshot", {})
        assessment = screenshot.get("message_assessment") or {}
        for signal in assessment.get("signals", []):
            if isinstance(signal, dict):
                merged.append(signal)
        unique: dict[tuple[str, str], dict[str, Any]] = {}
        for item in merged:
            unique[(str(item.get("type", "signal")), str(item.get("span", "")))] = item
        return list(unique.values())

    def assess(
        self,
        modules: dict[str, dict[str, Any]],
        signals: list[dict[str, Any]] | None = None,
        uncertainty_notes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return 0–100 risk, normalized contributions, caveats, and recommendations."""
        available: dict[str, tuple[float, dict[str, Any]]] = {}
        score_fields = {
            "scam": "scam_probability",
            "url": "phishing_probability",
            "ai_image": "ai_probability",
            "manipulation": "manipulation_score",
        }
        for name, field in score_fields.items():
            block = modules.get(name)
            if block is None or field not in block:
                continue
            try:
                probability = float(block[field])
            except (TypeError, ValueError):
                continue
            if 0 <= probability <= 1:
                available[name] = (probability, block)
        if available:
            weight_sum = sum(self.weights[name] for name in available)
            normalized = {name: self.weights[name] / weight_sum for name in available}
            contributions = [
                {
                    "module": name,
                    "probability": probability,
                    "weight": normalized[name],
                    "weighted_points": probability * normalized[name] * 100,
                }
                for name, (probability, _) in available.items()
            ]
            weighted_average = sum(
                probability * normalized[name]
                for name, (probability, _) in available.items()
            )
            if self.fusion_method == "maximum":
                overall = max(probability for probability, _ in available.values())
            elif self.fusion_method == "noisy_or":
                from math import prod

                overall = 1 - prod(
                    (1 - probability) ** normalized[name]
                    for name, (probability, _) in available.items()
                )
            else:
                overall = weighted_average
            weighted_average_score = weighted_average * 100
        else:
            normalized = {}
            contributions = []
            overall = 0.0
            weighted_average_score = 0.0

        all_signals = self._signals(modules, signals or [])
        types = {str(signal.get("type", "")).casefold() for signal in all_signals}
        url_probability = available.get("url", (0.0, {}))[0]
        notes = list(uncertainty_notes or [])
        notes.append(
            "The combined score is a heuristic fusion and has not been separately calibrated."
        )
        if not available:
            notes.append(
                "No model produced a usable score; the displayed score is a neutral fallback."
            )
        if "url" not in available:
            notes.append("URL risk was not assessed for this input.")
        if "ai_image" not in available:
            notes.append("AI-image probability was not assessed for this input.")
        if "manipulation" not in available:
            notes.append(
                "Image-manipulation indicators were not assessed for this input."
            )

        # A strong independent warning is combined with noisy-OR, then enforces a safety floor.
        boost = 0.0
        if url_probability >= self.strong_url_threshold:
            boost = max(boost, url_probability)
            overall = max(overall, self.strong_url_floor / 100)
            notes.append(
                "A strong URL phishing estimate raises the combined-risk floor."
            )
        if types.intersection({"credential_request", "otp", "pin", "password_request"}):
            boost = max(boost, 0.65)
            overall = max(overall, self.credential_floor / 100)
            notes.append(
                "A credential or one-time-code request raises the combined-risk floor."
            )
        if boost > 0:
            overall = 1 - (1 - overall) * (1 - boost)
        overall = float(min(100, max(0, overall * 100)))

        recommendations: list[str] = []
        if "url" in available and url_probability >= 0.4:
            recommendations.append(
                "Do not click the link until its domain is independently checked."
            )
        if types.intersection({"credential_request", "otp", "pin", "password_request"}):
            recommendations.append(
                "Do not share an OTP, password, or PIN in response to this content."
            )
        if "scam" in available and available["scam"][0] >= 0.4:
            recommendations.append(
                "Verify the sender through an official channel you locate independently."
            )
        if "ai_image" in available and available["ai_image"][0] >= 0.5:
            recommendations.append(
                "Treat the image origin as uncertain and seek an independent source."
            )
        if not recommendations:
            recommendations.append(
                "This estimate is not proof of safety; verify unexpected requests independently."
            )
        if any("not a forensic certification" in str(note).lower() for note in notes):
            recommendations.append(
                "Image manipulation indicators are indicative, not conclusive."
            )

        contributions.sort(key=lambda item: item["weighted_points"], reverse=True)
        blocks = {
            name: {
                "available": name in available,
                "probability": available[name][0] if name in available else None,
                "weight": normalized.get(name),
                "assessment": available[name][1] if name in available else None,
            }
            for name in MODULE_KEYS
        }
        return {
            "overall_score": round(overall, 2),
            "weighted_average_score": round(weighted_average_score, 2),
            "fusion_method": self.fusion_method,
            "level": self._level(overall),
            "wording": "The available checks show characteristics associated with digital-content risk; this is a probabilistic assessment.",
            "contributing_factors": contributions,
            "modules": blocks,
            "uncertainty_notes": sorted(set(notes)),
            "recommendations": list(dict.fromkeys(recommendations)),
        }
