"""Unit and integration checks for NLP signals and predictor edge cases."""

from __future__ import annotations

from ml.nlp.predictor import ScamMessagePredictor
from ml.nlp.signals import detect_signals


def test_signal_offsets_cover_expected_suspicious_categories() -> None:
    text = "URGENT: Your bank account will be suspended. Send payment and confirm OTP; you have won a free gift at https://verify.example.com"
    signals = detect_signals(text)
    types = {signal["type"] for signal in signals}
    assert {
        "urgency",
        "impersonation",
        "threat_or_suspension",
        "money_request",
        "credential_request",
        "link",
        "unrealistic_reward",
    } <= types
    assert all(
        text[signal["start"] : signal["end"]] == signal["span"] for signal in signals
    )


def test_signal_detector_handles_empty_and_non_english_input() -> None:
    assert detect_signals("") == []
    assert detect_signals("یہ ایک عام اطلاع ہے 🙂") == []
    result = detect_signals("¡Actúa ahora! Usa tu contraseña aquí: https://ejemplo.xyz")
    assert {signal["type"] for signal in result} >= {"credential_request", "link"}


def test_packaged_predictor_handles_empty_long_and_unicode_messages() -> None:
    predictor = ScamMessagePredictor(explanation_samples=50)
    empty = predictor.predict("")
    assert empty["scam_probability"] == 0.5
    assert empty["label"] == "scam"
    assert empty["confidence_level"] == "Low"
    assert isinstance(empty["category_probs"], dict)

    unicode_result = predictor.predict("سلام دوست، آپ کا اکاؤنٹ بند ہو سکتا ہے 🙂")
    assert 0.0 <= unicode_result["scam_probability"] <= 1.0
    assert unicode_result["label"] in {"scam", "legit"}

    long_result = predictor.predict(
        ("Free prize! Send your OTP urgently. " * 2000) + "tail"
    )
    assert long_result["signals"]
    assert all(
        signal["end"] <= len(("Free prize! Send your OTP urgently. " * 2000) + "tail")
        for signal in long_result["signals"]
    )
    assert long_result["recommendation_hints"]
