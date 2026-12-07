from __future__ import annotations

import io
import shutil
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError
from rapidocr_onnxruntime import RapidOCR

_ENGINE: Any = None


@dataclass(frozen=True)
class OCRResult:
    """OCR text, word detections, and image quality observations."""

    text: str
    mean_confidence: float
    region_count: int
    words: list[dict[str, Any]]
    quality_flags: list[str]
    engine: str


def _quality(image: Image.Image) -> list[str]:
    flags: list[str] = []
    if min(image.size) < 400:
        flags.append("low-res")
    gray = ImageOps.grayscale(image)
    if ImageStat.Stat(gray).stddev[0] < 28:
        flags.append("low-contrast")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    if ImageStat.Stat(edges).mean[0] < 7:
        flags.append("blurry")
    return flags


def extract_text(image_bytes: bytes) -> OCRResult:
    """Read an image in memory; prefer Tesseract when its executable exists."""
    global _ENGINE
    if not image_bytes:
        raise ValueError("Image content is empty.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            flags = _quality(image)
            gray = ImageOps.grayscale(image)
            if min(gray.size) < 900:
                scale = min(3.0, 900 / min(gray.size))
                gray = gray.resize(
                    (round(gray.width * scale), round(gray.height * scale)),
                    Image.Resampling.LANCZOS,
                )
            gray = gray.filter(ImageFilter.MedianFilter(3))
            pixels = np.asarray(gray)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The supplied bytes are not a readable image.") from exc
    executable = shutil.which("tesseract")
    if executable:
        try:
            import pytesseract
            from pytesseract import Output

            data = pytesseract.image_to_data(
                pixels, output_type=Output.DICT, config="--psm 11"
            )
            words = [
                {
                    "text": str(word),
                    "confidence": max(0.0, float(conf) / 100),
                    "bbox": [
                        int(data["left"][i]),
                        int(data["top"][i]),
                        int(data["width"][i]),
                        int(data["height"][i]),
                    ],
                }
                for i, (word, conf) in enumerate(
                    zip(data["text"], data["conf"], strict=True)
                )
                if word.strip() and float(conf) >= 0
            ]
            engine = "tesseract"
        except (ImportError, RuntimeError, OSError):
            words, engine = [], "rapidocr"
    else:
        words, engine = [], "rapidocr"
    if engine == "rapidocr":
        if _ENGINE is None:
            _ENGINE = RapidOCR()
        detections, _ = _ENGINE(pixels)
        if detections:
            for detection in detections:
                word = str(detection[1]).strip()
                if not word:
                    continue
                box = np.asarray(detection[0], dtype=float)
                left, top = box.min(axis=0)
                right, bottom = box.max(axis=0)
                words.append(
                    {
                        "text": word,
                        "confidence": float(detection[2]),
                        "bbox": [
                            int(left),
                            int(top),
                            int(right - left),
                            int(bottom - top),
                        ],
                    }
                )
    confidence = (
        sum(item["confidence"] for item in words) / len(words) if words else 0.0
    )
    return OCRResult(
        "\n".join(item["text"] for item in words),
        confidence,
        len(words),
        words,
        flags,
        engine,
    )
