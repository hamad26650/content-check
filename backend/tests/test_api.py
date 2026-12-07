"""Endpoint and security checks using deterministic local fake predictors."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from backend.app.main import create_app
from backend.app.services.file_validation import sanitize_filename
from backend.app.services.model_registry import ModelRegistry, ModelUnavailable


class FakeNLP:
    def predict(self, text: str) -> dict[str, Any]:
        return {
            "scam_probability": 0.8 if "verify" in text.casefold() else 0.1,
            "label": "scam" if "verify" in text.casefold() else "legit",
            "category": "account-verification",
            "category_probs": {"account-verification": 1.0},
            "confidence_level": "Medium",
            "signals": (
                [
                    {
                        "type": "credential_request",
                        "span": "OTP",
                        "start": 0,
                        "end": 3,
                        "reason": "credential request",
                    }
                ]
                if "otp" in text.casefold()
                else []
            ),
            "highlights": [],
            "recommendation_hints": [],
        }


class FakeURL:
    def predict(self, url: str) -> dict[str, Any]:
        score = 0.93 if "login" in url.casefold() else 0.05
        return {
            "phishing_probability": score,
            "risk_level": "High" if score > 0.7 else "Low",
            "factors": [],
            "normalized_url": url,
            "warnings": ["Offline assessment"],
        }


class FakeImage:
    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        return {
            "ai_probability": 0.55,
            "real_probability": 0.45,
            "assessment": "Uncertain",
            "confidence_level": "Low",
            "warnings": [],
            "quality_flags": {"resolution": "adequate"},
        }


class FakeRegistry:
    def __init__(self) -> None:
        self.models = {"scam": FakeNLP(), "url": FakeURL(), "ai_image": FakeImage()}

    def load_all(self) -> None:
        return None

    def get(self, name: str) -> Any:
        return self.models[name]

    def status(self) -> dict[str, dict[str, Any]]:
        return {
            name: {"available": True, "error": None, "loaded_once": True}
            for name in self.models
        }


def png_bytes(size: tuple[int, int] = (700, 180)) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", size, "white")
    ImageDraw.Draw(image).text(
        (20, 50), "Visit https://example.org now", fill="black", font=ImageFont.truetype("arial.ttf", 32)
    )
    image.save(buffer, "PNG")
    return buffer.getvalue()


def png_header(width: int, height: int) -> bytes:
    """Make a small valid PNG header with huge declared pixel dimensions."""
    output = io.BytesIO()
    Image.new("RGB", (1, 1), "white").save(output, "PNG")
    data = bytearray(output.getvalue())
    ihdr = struct.pack(">II", width, height) + bytes(data[24:29])
    data[16:29] = ihdr
    data[29:33] = struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    return bytes(data)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(
        "AUTHENTICITY_DATABASE_URL", f"sqlite:///{tmp_path / 'history.sqlite'}"
    )
    from backend.app.services import history

    history._engine = None
    history._sessions = None
    with TestClient(create_app(FakeRegistry())) as test_client:
        yield test_client


def test_health_models_and_request_id(client: TestClient) -> None:
    response = client.get(
        "/api/v1/health",
        headers={"X-Request-ID": "00000000-0000-0000-0000-000000000041"},
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"].endswith("0041")
    assert response.json()["status"] == "healthy"
    assert client.get("/api/v1/models").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_text_email_and_url_endpoints(client: TestClient) -> None:
    text = client.post("/api/v1/analyze/text", json={"text": "Verify your OTP"})
    email = client.post(
        "/api/v1/analyze/email",
        json={
            "text": "From: help@example.com\nSubject: Verify\n\nVerify the OTP at https://x.example.com/login"
        },
    )
    url = client.post(
        "/api/v1/analyze/url", json={"url": "https://bad.example.com/login"}
    )
    assert text.status_code == email.status_code == url.status_code == 200
    assert text.json()["risk_assessment"]["overall_score"] >= 65
    assert text.json()["risk_assessment"]["level"] in {"Moderate", "High", "Very High"}
    assert 0 <= text.json()["analysis"]["text"]["scam_probability"] <= 1
    assert text.json()["analysis"]["text"]["signals"]
    assert url.json()["analysis"]["url"]["phishing_probability"] == 0.93
    assert (
        "official"
        in " ".join(email.json()["risk_assessment"]["recommendations"]).lower()
    )


def test_image_screenshot_and_combined_endpoints(client: TestClient) -> None:
    content = png_bytes()
    image = client.post(
        "/api/v1/analyze/image", files={"file": ("image.png", content, "image/png")}
    )
    screenshot = client.post(
        "/api/v1/analyze/screenshot",
        files={"file": ("screen.png", content, "image/png")},
    )
    combined = client.post(
        "/api/v1/analyze/combined",
        data={"text": "verify OTP", "url": "https://bad.example.com/login"},
        files={
            "image": ("../../safe.png", content, "image/png"),
            "screenshot": ("screen.png", content, "image/png"),
        },
    )
    assert image.status_code == screenshot.status_code == combined.status_code == 200
    assert 0 <= image.json()["analysis"]["image"]["ai_probability"] <= 1
    assert image.json()["analysis"]["forensics"]["manipulation_score"] >= 0
    assert "ocr" in screenshot.json()["analysis"]
    assert screenshot.json()["analysis"]["ocr"]["text"]
    assert screenshot.json()["analysis"]["urls"][0]["url"] == "https://example.org"
    assert combined.json()["risk_assessment"]["modules"]["url"]["available"]


def test_pdf_history_explicit_save_and_delete(client: TestClient) -> None:
    body = {
        "result": {
            "analysis": {"kind": "test"},
            "risk_assessment": {
                "overall_score": 42,
                "level": "Moderate",
                "recommendations": ["Verify independently"],
            },
        }
    }
    pdf = client.post("/api/v1/report/pdf", json=body)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    rejected = client.post("/api/v1/history", json={"save": False, **body})
    assert rejected.status_code == 422
    saved = client.post("/api/v1/history", json={"save": True, **body})
    assert saved.status_code == 200 and saved.json()["saved"] is True
    deleted = client.delete(f"/api/v1/history/{saved.json()['id']}")
    assert deleted.status_code == 200
    assert client.delete(f"/api/v1/history/{saved.json()['id']}").status_code == 404


def test_upload_security_checks(client: TestClient) -> None:
    oversized = client.post(
        "/api/v1/analyze/image",
        files={"file": ("big.png", b"0" * (15 * 1024 * 1024 + 1), "image/png")},
    )
    mismatch = client.post(
        "/api/v1/analyze/image",
        files={"file": ("image.png", png_bytes(), "text/plain")},
    )
    corrupt = client.post(
        "/api/v1/analyze/image", files={"file": ("bad.png", b"not image", "image/png")}
    )
    zip_bomb = client.post(
        "/api/v1/analyze/image",
        files={"file": ("large.png", png_header(100_000, 100_000), "image/png")},
    )
    huge_text = client.post("/api/v1/analyze/text", json={"text": "x" * 20_001})
    traversal = client.post(
        "/api/v1/analyze/image",
        files={"file": ("../../../../private.png", png_bytes(), "image/png")},
    )
    assert oversized.status_code == 413
    assert mismatch.status_code == 415
    assert corrupt.status_code == 400
    assert zip_bomb.status_code == 413
    assert huge_text.status_code == 422
    assert traversal.status_code == 200
    for response in (oversized, mismatch, corrupt, zip_bomb, huge_text):
        assert "error" in response.json()
        assert response.json()["error"]["request_id"]


def test_combined_requires_at_least_one_input(client: TestClient) -> None:
    response = client.post("/api/v1/analyze/combined", data={})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "EMPTY_ANALYSIS"


def test_text_injection_strings_are_processed_as_plain_text(client: TestClient) -> None:
    payload = "<script>alert(1)</script> ' OR 1=1 -- ${7*7}"
    response = client.post("/api/v1/analyze/text", json={"text": payload})
    assert response.status_code == 200
    assert isinstance(response.json()["risk_assessment"]["overall_score"], (int, float))
    assert "error" not in response.json()


def test_rate_limit_has_structured_error_and_request_id() -> None:
    with TestClient(create_app(FakeRegistry(), rate_limit=1)) as limited:
        assert limited.get("/api/v1/health").status_code == 200
        response = limited.get("/api/v1/health")
        assert response.status_code == 429
        assert response.headers.get("x-request-id")
        assert response.json()["error"]["code"] == "RATE_LIMITED"


def test_model_registry_caches_and_bounds_lazy_retry() -> None:
    calls = {"ok": 0, "missing": 0}

    def good() -> object:
        calls["ok"] += 1
        return object()

    def bad() -> object:
        calls["missing"] += 1
        raise FileNotFoundError("artifact unavailable")

    registry = ModelRegistry({"ok": good, "missing": bad})
    registry.load_all()
    first = registry.get("ok")
    assert registry.get("ok") is first
    with pytest.raises(ModelUnavailable):
        registry.get("missing")
    with pytest.raises(ModelUnavailable):
        registry.get("missing")
    assert calls == {"ok": 1, "missing": 2}


def test_missing_artifact_degrades_health_and_returns_clear_503() -> None:
    def missing() -> object:
        raise FileNotFoundError("local model artifact is missing")

    registry = ModelRegistry({"scam": missing})
    with TestClient(create_app(registry)) as client:
        assert client.get("/api/v1/health").json()["status"] == "degraded"
        response = client.post("/api/v1/analyze/text", json={"text": "sample"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        assert "artifact is missing" in response.json()["error"]["message"]


def test_filename_is_sanitized_without_becoming_a_path() -> None:
    assert sanitize_filename("../../private file.png") == "private_file.png"
    assert sanitize_filename("..\\..\\private.png") == "private.png"
