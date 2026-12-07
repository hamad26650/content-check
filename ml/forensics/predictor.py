from __future__ import annotations

import base64
import io
import time
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps, UnidentifiedImageError

MAX_BYTES = 15 * 1024 * 1024


def _decode(data: bytes) -> Image.Image:
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES:
        raise ValueError("Image is empty or exceeds the 15 MiB analysis limit.")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.width * opened.height > 40_000_000:
                raise ValueError("Image exceeds the safe pixel limit.")
            opened.seek(0)
            return ImageOps.exif_transpose(opened.copy()).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The supplied bytes are not a readable image.") from exc


def _features(image: Image.Image) -> tuple[float, float, float, np.ndarray]:
    gray = ImageOps.grayscale(image)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")
    ela = np.asarray(ImageChops.difference(image, recompressed), dtype=np.float32)
    ela_mean = float(ela.mean() / 255.0)
    ela_std = float(ela.std() / 255.0)
    residual = np.asarray(gray, dtype=np.float32) - np.asarray(
        gray.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32
    )
    blocks = [
        residual[y : y + 64, x : x + 64].std()
        for y in range(0, residual.shape[0], 64)
        for x in range(0, residual.shape[1], 64)
        if residual[y : y + 64, x : x + 64].size
    ]
    inconsistency = (
        float(np.std(blocks) / (np.mean(blocks) + 1e-6)) if len(blocks) > 1 else 0.0
    )
    heat = np.clip(np.mean(ela, axis=2), 0, 255)
    return ela_mean, ela_std, inconsistency, heat


def _copy_move(image: Image.Image) -> tuple[list[list[int]], int]:
    try:
        import cv2

        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        detector = (
            cv2.SIFT_create(nfeatures=800)
            if hasattr(cv2, "SIFT_create")
            else cv2.ORB_create(nfeatures=1000)
        )
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 8:
            return [], 0
        norm = cv2.NORM_L2 if descriptors.dtype == np.float32 else cv2.NORM_HAMMING
        pairs = cv2.BFMatcher(norm).knnMatch(descriptors, descriptors, k=2)
        matches = [
            m
            for pair in pairs
            if len(pair) == 2
            for m, n in [pair]
            if m.queryIdx != m.trainIdx and m.distance < 0.65 * n.distance
        ]
        regions: list[list[int]] = []
        for match in matches[:30]:
            x, y = keypoints[match.queryIdx].pt
            xx, yy = keypoints[match.trainIdx].pt
            if np.hypot(x - xx, y - yy) < min(image.size) * 0.08:
                continue
            radius = max(10, min(image.size) // 18)
            for px, py in ((x, y), (xx, yy)):
                regions.append(
                    [
                        max(0, int(px - radius)),
                        max(0, int(py - radius)),
                        min(image.width, 2 * radius),
                        min(image.height, 2 * radius),
                    ]
                )
        return regions[:20], len(matches)
    except (ImportError, AttributeError, RuntimeError, ValueError):
        return [], 0


def analyze(image_bytes: bytes) -> dict[str, Any]:
    """Compute visual manipulation indicators; results are indicative, not conclusive."""
    started = time.perf_counter()
    image = _decode(image_bytes)
    ela_mean, ela_std, noise_inconsistency, heat = _features(image)
    regions, match_count = _copy_move(image)
    ela_signal = min(1.0, ela_std * 7.0 + ela_mean * 5.0)
    noise_signal = min(1.0, max(0.0, (noise_inconsistency - 0.25) / 1.5))
    copy_signal = min(1.0, match_count / 18.0)
    score = float(
        min(1.0, 0.34 * ela_signal + 0.33 * noise_signal + 0.33 * copy_signal)
    )
    indicators = [
        {
            "type": "error_level_analysis",
            "score": ela_signal,
            "reason": "JPEG recompression differences are spatially uneven; editing and ordinary image processing can both cause this.",
        },
        {
            "type": "noise_residual",
            "score": noise_signal,
            "reason": "Local high-frequency noise varies across image blocks.",
        },
        {
            "type": "copy_move_matches",
            "score": copy_signal,
            "match_count": match_count,
            "reason": "Repeated keypoint patterns may indicate copied regions, but repeated natural textures can also match.",
        },
    ]
    heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1.0)
    overlay = np.zeros((*heat.shape, 4), dtype=np.uint8)
    overlay[..., :3] = (232, 66, 15)
    overlay[..., 3] = np.uint8(heat * 140)
    result = Image.alpha_composite(
        image.convert("RGBA"), Image.fromarray(overlay, "RGBA")
    )
    from PIL import ImageDraw

    draw = ImageDraw.Draw(result)
    for x, y, width, height in regions:
        draw.rectangle((x, y, x + width, y + height), outline="#E8420F", width=2)
    output = io.BytesIO()
    result.save(output, "PNG")
    return {
        "manipulation_score": score,
        "indicators": indicators,
        "regions": regions,
        "heatmap_png_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        "caveats": [
            "Indicative, not conclusive; this is not a forensic certification.",
            "No trusted original was supplied for comparison; recompression, resizing, screenshots, and natural textures can trigger signals.",
            "The available manipulation samples are synthetic evaluation examples only.",
        ],
        "latency_ms": (time.perf_counter() - started) * 1000,
    }
