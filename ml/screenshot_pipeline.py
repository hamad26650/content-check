from __future__ import annotations

import io
import re
import time
from typing import Any

from PIL import Image, ImageOps

from ml.forensics.predictor import analyze as analyze_forensics
from ml.ocr.reader import extract_text

URL_PATTERN = re.compile(
    r"(?i)(?:hxxps?://|https?://|www\.)[^\s]+|(?:[a-z0-9-]+\.)+(?:com|net|org|edu|gov|io|co|example)(?:/[^\s]*)?"
)
EMAIL_PATTERN = re.compile(r"(?i)\b([A-Z0-9._%+-]{1,64})@([A-Z0-9.-]+\.[A-Z]{2,})\b")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{6,}\d)(?!\w)")
MONEY_PATTERN = re.compile(
    r"(?i)(?:[$â‚¬Â£]\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:USD|EUR|GBP|AED|PKR)\b)"
)


def normalize_url_candidate(candidate: str) -> str:
    """Normalize common deliberately obfuscated URL forms without network access."""
    value = re.sub(
        r"(?i)hxxps?",
        lambda match: "https" if "s" in match.group(0).lower() else "http",
        candidate,
    )
    value = re.sub(r"(?i)\s*\[\.\]\s*|\s*\(dot\)\s*", ".", value)
    value = re.sub(r"(?i)\s+", "", value).rstrip(".,;:!?_")
    if value.lower().startswith("www."):
        value = "http://" + value
    return value


def extract_urls(text: str) -> list[dict[str, str]]:
    """Extract readable and obfuscated URL strings, preserving their display form."""
    output: list[dict[str, str]] = []
    seen: set[str] = set()
    url_text = EMAIL_PATTERN.sub(" ", text)
    for match in URL_PATTERN.finditer(url_text):
        raw = match.group(0)
        normalized = normalize_url_candidate(raw)
        key = normalized.casefold()
        if key not in seen:
            seen.add(key)
            output.append({"observed": raw, "normalized": normalized})
    # Explicitly catch hxxp links with OCR-inserted spaces around separators.
    for match in re.finditer(r"(?i)h\s*x\s*x\s*p\s*s?\s*:\s*/\s*/[^\s]+", url_text):
        raw = match.group(0)
        normalized = normalize_url_candidate(raw)
        if normalized.casefold() not in seen:
            seen.add(normalized.casefold())
            output.append({"observed": raw, "normalized": normalized})
    return output


def _mask_email(value: str) -> str:
    name, domain = value.split("@", 1)
    return f"{name[:1]}***@{domain}"


def _entities(text: str) -> list[dict[str, str]]:
    values: list[dict[str, str]] = []
    for match in EMAIL_PATTERN.finditer(text):
        values.append({"type": "email", "masked": _mask_email(match.group(0))})
    for match in PHONE_PATTERN.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) >= 8:
            values.append({"type": "phone", "masked": "***-***-" + digits[-4:]})
    for match in MONEY_PATTERN.finditer(text):
        values.append({"type": "money", "masked": "[amount]"})
    return values


def _redact_text(text: str) -> str:
    """Mask contact and payment values in any user-visible text field."""
    text = EMAIL_PATTERN.sub(lambda match: _mask_email(match.group(0)), text)
    text = PHONE_PATTERN.sub(
        lambda match: "***-***-" + re.sub(r"\D", "", match.group(0))[-4:]
        if len(re.sub(r"\D", "", match.group(0))) >= 8
        else match.group(0),
        text,
    )
    return MONEY_PATTERN.sub("[amount]", text)


def _redact_nested(value: Any) -> Any:
    """Apply privacy masking recursively to model explanation strings."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, list):
        return [_redact_nested(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_nested(item) for key, item in value.items()}
    return value


def _image_crops(image: Image.Image) -> list[Image.Image]:
    """Find large, visually distinct rectangular areas, excluding text-scale boxes."""
    try:
        import cv2
        import numpy as np

        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 45, 130)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 11))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        minimum = image.width * image.height * 0.08
        boxes = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            area = width * height
            if (
                area >= minimum
                and width / max(height, 1) > 0.45
                and height > 80
                and area < image.width * image.height * 0.72
            ):
                boxes.append((area, x, y, width, height))
        return [
            image.crop((x, y, x + width, y + height))
            for _, x, y, width, height in sorted(boxes, reverse=True)[:3]
        ]
    except (ImportError, ValueError, RuntimeError):
        return []


class ScreenshotPipeline:
    """Route screenshot or pasted-email content through local trained modules."""

    def __init__(self, nlp: Any = None, url: Any = None, image: Any = None) -> None:
        self._nlp, self._url, self._image = nlp, url, image

    @property
    def nlp(self) -> Any:
        if self._nlp is None:
            from ml.nlp.predictor import ScamMessagePredictor

            self._nlp = ScamMessagePredictor()
        return self._nlp

    @property
    def url(self) -> Any:
        if self._url is None:
            from ml.url.predictor import URLPredictor

            self._url = URLPredictor()
        return self._url

    @property
    def image(self) -> Any:
        if self._image is None:
            from ml.image.predictor import ImagePredictor

            self._image = ImagePredictor()
        return self._image

    def analyze_screenshot(
        self, image_bytes: bytes, run_forensics: bool = True
    ) -> dict[str, Any]:
        """Analyze one screenshot in memory and return structured local assessments."""
        started = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as opened:
            screenshot = ImageOps.exif_transpose(opened.copy()).convert("RGB")
        ocr = extract_text(image_bytes)
        text = ocr.text
        urls = extract_urls(text)
        regions = _image_crops(screenshot)
        warnings: list[str] = []
        if ocr.mean_confidence < 0.60:
            warnings.append(
                "Low OCR confidence; text and URL results may be unreliable."
            )
        if ocr.quality_flags:
            warnings.append(
                "Screenshot quality flags: " + ", ".join(ocr.quality_flags) + "."
            )
        route_text = re.sub(r"\s+", " ", text).strip()
        nlp_result = self.nlp.predict(route_text) if route_text else None
        nlp_result = _redact_nested(nlp_result)
        url_results = [
            {
                "url": item["normalized"],
                "assessment": self.url.predict(item["normalized"]),
            }
            for item in urls
        ]
        image_results = []
        for crop in regions:
            buffer = io.BytesIO()
            crop.save(buffer, "PNG")
            image_results.append(self.image.predict(buffer.getvalue()))
        forensic_result = analyze_forensics(image_bytes) if run_forensics else None
        redacted_text = _redact_text(text)
        return {
            "input_type": "screenshot",
            "ocr": {
                "text": redacted_text,
                "average_confidence": ocr.mean_confidence,
                "word_count": ocr.region_count,
                "engine": ocr.engine,
                "quality_flags": ocr.quality_flags,
            },
            "entities": _entities(text),
            "urls": url_results,
            "message_assessment": nlp_result,
            "embedded_image_regions": len(regions),
            "image_assessments": image_results,
            "forensics": forensic_result,
            "warnings": warnings,
            "latency_ms": (time.perf_counter() - started) * 1000,
        }

    def analyze_email(
        self, email_text: str, run_forensics: bool = False
    ) -> dict[str, Any]:
        """Analyze pasted email text using the same text, URL, and entity routes."""
        if not isinstance(email_text, str):
            raise TypeError("email_text must be a string")
        subject = next(
            (
                line.split(":", 1)[1].strip()
                for line in email_text.splitlines()
                if line.lower().startswith("subject:")
            ),
            "",
        )
        sender = next(
            (
                line.split(":", 1)[1].strip()
                for line in email_text.splitlines()
                if line.lower().startswith(("from:", "sender:"))
            ),
            "",
        )
        urls = extract_urls(email_text)
        body = "\n".join(
            line
            for line in email_text.splitlines()
            if not line.lower().startswith(
                ("subject:", "from:", "sender:", "to:", "date:")
            )
        )
        redacted = EMAIL_PATTERN.sub(lambda m: _mask_email(m.group(0)), body)
        redacted = _redact_text(redacted)
        message_assessment = self.nlp.predict(body[:4000]) if body.strip() else None
        return {
            "input_type": "email",
            "subject": _redact_text(subject),
            "sender": _mask_email(sender)
            if EMAIL_PATTERN.fullmatch(sender)
            else sender,
            "text": redacted,
            "entities": _entities(email_text),
            "urls": [
                {
                    "url": item["normalized"],
                    "assessment": self.url.predict(item["normalized"]),
                }
                for item in urls
            ],
            "message_assessment": _redact_nested(message_assessment),
            "forensics": None if not run_forensics else None,
            "warnings": [
                "Email header fields are user-provided text and are not verified."
            ],
        }
