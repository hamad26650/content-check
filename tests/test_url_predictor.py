"""Tests for offline URL feature extraction and predictor edge cases."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from ml.url.features import FEATURE_NAMES, URLFeatureExtractor, normalize_url
from ml.url.predictor import URLPredictor


def test_feature_extractor_is_fixed_shape_and_finite() -> None:
    urls = [
        "example.com",
        "https://user@example.com/a/b?x=1",
        "https://192.0.2.1/login",
        "https://xn--e1afmkfd.example",
    ]
    matrix = URLFeatureExtractor().fit_transform(urls)
    assert list(matrix.columns) == list(FEATURE_NAMES)
    assert matrix.shape == (4, len(FEATURE_NAMES))
    assert (
        matrix.map(lambda value: pd.notna(value) and abs(value) < float("inf"))
        .all()
        .all()
    )
    assert matrix.iloc[1]["at_count"] >= 1
    assert matrix.iloc[2]["host_is_ip"] == 1
    assert matrix.iloc[3]["punycode_host"] == 1


@pytest.mark.parametrize("value", [None, "", "   ", 10])
def test_empty_or_non_string_input_is_handled(value: object) -> None:
    normalized, warnings = normalize_url(value)
    assert normalized == ""
    assert warnings


def test_missing_scheme_unicode_and_long_input_are_handled() -> None:
    normalized, warnings = normalize_url("пример.рф/path")
    assert normalized.startswith("https://xn--")
    unicode_features = URLFeatureExtractor().transform(["пример.рф/path"])
    assert unicode_features.iloc[0]["unicode_host"] == 1
    assert any("scheme" in warning.lower() for warning in warnings)
    long_url, warnings = normalize_url("example.com/" + "a" * 25_000)
    assert len(long_url) < 20_100
    assert any("long" in warning.lower() for warning in warnings)


def test_group_kfold_keeps_domains_disjoint() -> None:
    groups = [
        "a.test",
        "a.test",
        "b.test",
        "b.test",
        "c.test",
        "c.test",
        "d.test",
        "d.test",
    ]
    X = list(range(len(groups)))
    for train_indices, validation_indices in GroupKFold(n_splits=4).split(
        X, groups=groups
    ):
        assert not set(groups[index] for index in train_indices) & set(
            groups[index] for index in validation_indices
        )


def test_predictor_reports_probabilistic_warning_and_handles_unicode() -> None:
    artifact = (
        Path(__file__).resolve().parents[1] / "ml/url/artifacts/url_detector.joblib"
    )
    predictor = URLPredictor(artifact)
    result = predictor.predict("пример.рф/login")
    assert 0 <= result["phishing_probability"] <= 1
    assert result["risk_level"] in {"Very Low", "Low", "Moderate", "High", "Very High"}
    assert result["normalized_url"].startswith("https://xn--")
    assert result["factors"]
    assert any("contribution" in factor for factor in result["factors"])
    assert any("probabilistic" in warning.lower() for warning in result["warnings"])
    assert predictor.predict("")["risk_level"] in {
        "Very Low",
        "Low",
        "Moderate",
        "High",
        "Very High",
    }
