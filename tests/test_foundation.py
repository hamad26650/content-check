"""Smoke tests for the repository foundation and environment report shape."""

from ml.ocr.reader import extract_text
from report.palette import PALETTE
from scripts.check_env import collect


def test_palette_matches_required_visual_tokens() -> None:
    assert PALETTE == {
        "primary": "#E8420F",
        "pressed": "#B8330A",
        "ink": "#0A0A0A",
        "paper": "#FFFFFF",
        "grey_50": "#F3F3F3",
        "grey_200": "#D9D9D9",
        "grey_600": "#6B6B6B",
    }


def test_environment_report_has_required_checks() -> None:
    report = collect()
    assert report["python"]["supported"] is True
    assert {"available", "cuda_version", "device"} <= report["gpu_cuda"].keys()
    assert {"available", "executable"} <= report["tesseract"].keys()
    assert "available" in report["ocr_fallback"]


def test_ocr_rejects_empty_content_without_disk_storage() -> None:
    try:
        extract_text(b"")
    except ValueError as error:
        assert "empty" in str(error)
    else:
        raise AssertionError("Empty content must be rejected.")
