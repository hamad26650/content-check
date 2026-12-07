"""Weight normalization, nonlinear alert floors, and language checks."""

from backend.app.core.risk_engine import RiskEngine


def test_available_weights_renormalize_and_modules_are_explicit() -> None:
    result = RiskEngine().assess({"scam": {"scam_probability": 0.5}})
    assert result["overall_score"] == 50.0
    assert result["modules"]["scam"]["weight"] == 1.0
    assert result["modules"]["url"]["available"] is False
    assert result["level"] == "Moderate"


def test_selected_maximum_and_configured_weighted_score_are_both_reported() -> None:
    result = RiskEngine().assess(
        {"scam": {"scam_probability": 0.8}, "url": {"phishing_probability": 0.2}}
    )
    assert result["fusion_method"] == "maximum"
    assert result["overall_score"] == 0.8 * 100
    assert result["weighted_average_score"] < result["overall_score"]


def test_strong_url_and_credential_signals_cannot_be_diluted() -> None:
    result = RiskEngine().assess(
        {
            "scam": {"scam_probability": 0.1},
            "url": {"phishing_probability": 0.9},
            "ai_image": {"ai_probability": 0.02},
        },
        [{"type": "credential_request", "span": "OTP"}],
    )
    assert result["overall_score"] >= 75
    assert result["level"] in {"High", "Very High"}
    assert any("OTP" in message for message in result["recommendations"])


def test_levels_and_probabilistic_wording() -> None:
    engine = RiskEngine()
    expected = {0: "Very Low", 21: "Low", 41: "Moderate", 61: "High", 81: "Very High"}
    for score, level in expected.items():
        result = engine.assess({"scam": {"scam_probability": score / 100}})
        assert result["level"] == level
        assert "probabilistic" in result["wording"]
        assert "scammer" not in result["wording"].lower()


def test_unavailable_modules_are_not_counted() -> None:
    result = RiskEngine().assess({})
    assert result["overall_score"] == 0
    assert result["modules"]["scam"]["available"] is False
    assert any("No model" in note for note in result["uncertainty_notes"])
