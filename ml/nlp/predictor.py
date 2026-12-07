"""Load the packaged scam-message models once and provide privacy-friendly inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.nlp.signals import detect_signals

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = ROOT / "ml" / "nlp" / "artifacts" / "nlp_message_detector.joblib"


class ScamMessagePredictor:
    """CPU-friendly binary and scam-category predictor with local explanations."""

    def __init__(
        self,
        artifact_path: str | Path = DEFAULT_ARTIFACT,
        explanation_samples: int = 200,
    ) -> None:
        """Load trained vectorizers, classifiers, calibrator, and LIME explainer once."""
        self.artifact_path = Path(artifact_path)
        if not self.artifact_path.is_file():
            raise FileNotFoundError(
                f"NLP model artifact does not exist: {self.artifact_path}"
            )
        artifact = joblib.load(self.artifact_path)
        self.vectorizer = artifact["vectorizer"]
        self.binary_model = artifact["binary_model"]
        self.calibrator = artifact["calibrator"]
        self.category_vectorizer = artifact["category_vectorizer"]
        self.category_model = artifact["category_model"]
        self.max_chars = int(artifact.get("max_chars", 4000))
        self.model_name = str(artifact.get("model_name", "tfidf"))
        self.explanation_samples = max(50, explanation_samples)
        try:
            from lime.lime_text import LimeTextExplainer

            self._lime = LimeTextExplainer(
                class_names=["legitimate", "scam"], random_state=41, bow=True
            )
        except ImportError:
            self._lime = None

    def _scam_probability(self, texts: list[str]) -> np.ndarray:
        """Calibrate class scores for a batch of texts."""
        bounded = [text[: self.max_chars] for text in texts]
        matrix = self.vectorizer.transform(bounded)
        if hasattr(self.binary_model, "predict_proba"):
            class_index = list(self.binary_model.classes_).index("scam")
            raw = self.binary_model.predict_proba(matrix)[:, class_index]
        else:
            raw = self.binary_model.decision_function(matrix)
            if list(self.binary_model.classes_).index("scam") == 0:
                raw = -raw
        return np.clip(np.asarray(self.calibrator.predict(raw), dtype=float), 0.0, 1.0)

    def _explain(self, text: str, probability: float) -> list[dict[str, Any]]:
        """Generate local LIME token attributions and map them to original offsets."""
        if not text.strip():
            return []
        if self._lime is None:
            return []

        def predict_batch(values: list[str]) -> np.ndarray:
            scam = self._scam_probability(values)
            return np.column_stack((1.0 - scam, scam))

        try:
            explanation = self._lime.explain_instance(
                text[: self.max_chars],
                predict_batch,
                labels=(1,),
                num_features=12,
                num_samples=self.explanation_samples,
            )
            items: list[dict[str, Any]] = []
            lower_text = text.casefold()
            for token, weight in explanation.as_list(label=1):
                normalized = token.strip(" \t\r\n\"'.,!?;:()[]{}")
                if not normalized:
                    continue
                offset = lower_text.find(normalized.casefold())
                if offset < 0:
                    continue
                end = offset + len(normalized)
                direction = "raises" if weight >= 0 else "lowers"
                items.append(
                    {
                        "type": "model_attribution",
                        "start": offset,
                        "end": end,
                        "span": text[offset:end],
                        "weight": float(weight),
                        "reason": f"This text feature {direction} the model's scam estimate.",
                    }
                )
            return items
        except (ValueError, RuntimeError, IndexError):
            return []

    def predict(self, text: str) -> dict[str, Any]:
        """Return probabilities, category, confidence, explanations, and safe next steps."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        started = time.perf_counter()
        cleaned = text[: self.max_chars]
        probability = (
            float(self._scam_probability([cleaned])[0]) if cleaned.strip() else 0.5
        )
        label = "scam" if probability >= 0.5 else "legit"
        if label == "scam":
            category_matrix = self.category_vectorizer.transform([cleaned])
            category_values = self.category_model.predict_proba(category_matrix)[0]
            category_probs = {
                str(name): float(value)
                for name, value in zip(
                    self.category_model.classes_, category_values, strict=True
                )
            }
            category = max(category_probs, key=category_probs.get)
        else:
            category = "legitimate"
            category_probs = {"legitimate": 1.0}
        certainty = probability if label == "scam" else 1.0 - probability
        confidence_level = (
            "High" if certainty >= 0.85 else "Medium" if certainty >= 0.65 else "Low"
        )
        signals = detect_signals(text)[:30]
        model_highlights = self._explain(cleaned, probability)
        highlights = sorted(
            model_highlights + signals, key=lambda item: (item["start"], item["end"])
        )
        if label == "scam" or signals:
            recommendations = [
                "Do not share passwords, PINs, or one-time codes in response to this message.",
                "Verify the sender through an official website or phone number you find independently.",
            ]
            if any(signal["type"] == "link" for signal in signals):
                recommendations.append(
                    "Avoid opening the included link until you have independently checked its domain."
                )
            if any(signal["type"] == "money_request" for signal in signals):
                recommendations.append(
                    "Do not send money or gift cards until the request is verified through a trusted channel."
                )
        else:
            recommendations = [
                "This estimate is not proof that the message is safe; verify unexpected requests independently."
            ]
        return {
            "scam_probability": probability,
            "label": label,
            "category": category,
            "category_probs": category_probs,
            "confidence_level": confidence_level,
            "highlights": highlights,
            "signals": signals,
            "recommendation_hints": recommendations,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "model": self.model_name,
        }
