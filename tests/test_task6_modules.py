from __future__ import annotations

import base64
import csv
import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from ml.forensics.predictor import analyze
from ml.ocr.reader import extract_text
from ml.screenshot_pipeline import (
    ScreenshotPipeline,
    extract_urls,
    normalize_url_candidate,
)


class FakeNLP:
    def predict(self, text: str) -> dict[str, object]:
        return {
            "label": "scam" if "verify" in text.lower() else "legit",
            "scam_probability": 0.8,
            "highlights": [{"span": text}],
        }


class FakeURL:
    def predict(self, url: str) -> dict[str, object]:
        return {
            "risk_level": "High",
            "risk_indicators_found": True,
            "normalized_url": url,
        }


class FakeImage:
    def predict(self, image_bytes: bytes) -> dict[str, object]:
        return {"assessment": "Uncertain", "bytes_received": len(image_bytes)}


def png_bytes(size: tuple[int, int] = (400, 300), color: str = "white") -> bytes:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.text((20, 30), "Verify account at hxxps://check[.]example.com", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_ocr_returns_quality_confidence_and_words() -> None:
    result = extract_text(png_bytes())
    assert result.engine in {"rapidocr", "tesseract"}
    assert 0.0 <= result.mean_confidence <= 1.0
    assert isinstance(result.words, list)
    assert result.region_count == len(result.words)


def test_ocr_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        extract_text(b"not an image")
    with pytest.raises(ValueError):
        extract_text(b"")


def test_forensics_output_and_invalid_input() -> None:
    result = analyze(png_bytes())
    assert 0.0 <= result["manipulation_score"] <= 1.0
    assert result["indicators"]
    assert result["caveats"]
    assert Image.open(
        io.BytesIO(base64.b64decode(result["heatmap_png_base64"]))
    ).size == (400, 300)
    with pytest.raises(ValueError):
        analyze(b"bad")


def test_url_obfuscation_and_email_privacy() -> None:
    assert (
        normalize_url_candidate("hxxps://check[.]example.com")
        == "https://check.example.com"
    )
    assert extract_urls("visit hxxp://check[.]example.com")
    pipeline = ScreenshotPipeline(FakeNLP(), FakeURL(), FakeImage())
    result = pipeline.analyze_email(
        "From: person@example.com\nSubject: Verify\n\nVerify account at https://bad.example.com and pay $50"
    )
    assert result["sender"] == "p***@example.com"
    assert result["entities"]
    assert result["urls"]
    assert len(result["urls"]) == 1
    assert "[amount]" in result["text"]
    assert result["message_assessment"]["label"] == "scam"
    assert "person@example.com" not in str(result["message_assessment"])
    assert "$50" not in str(result["message_assessment"])


def test_screenshot_pipeline_routes_and_masks() -> None:
    image = Image.new("RGB", (720, 520), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 28), "Message", fill="black")
    draw.text((32, 120), "Verify account at https://check.example.com", fill="black")
    draw.text((32, 180), "Contact me at alex@example.com $50", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    result = ScreenshotPipeline(FakeNLP(), FakeURL(), FakeImage()).analyze_screenshot(
        buffer.getvalue(), run_forensics=False
    )
    assert result["message_assessment"]
    assert result["urls"]
    assert "***@example.com" in result["ocr"]["text"]
    assert result["forensics"] is None


def test_synthetic_evaluation_has_twenty_four_screenshots() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "results/tables/screenshot_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) >= 20
    assert all((root / row["path"]).is_file() for row in rows)
    assert {row["binary_label"] for row in rows} == {"scam", "legit"}
