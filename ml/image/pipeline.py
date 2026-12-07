"""Safe, EXIF-aware image input and augmentation pipeline."""

from __future__ import annotations

import io
import random
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MIN_SIDE = 16
INPUT_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@dataclass
class DecodedImage:
    """Validated first frame plus quality metadata for model input."""

    image: Image.Image
    original_size: tuple[int, int]
    image_format: str
    compression_estimate: str
    animated: bool


def _compression_estimate(image: Image.Image) -> str:
    if image.format not in {"JPEG", "JPG"}:
        return "unknown"
    tables = getattr(image, "quantization", None) or {}
    values = [number for table in tables.values() for number in table]
    if not values:
        return "unknown"
    average = float(np.mean(values))
    return "low" if average < 10 else "moderate" if average < 24 else "high"


def decode_image(image_bytes: bytes) -> tuple[DecodedImage | None, list[str]]:
    """Validate untrusted bytes and convert a safe EXIF-correct RGB image."""
    warnings_list: list[str] = []
    if not isinstance(image_bytes, bytes) or not image_bytes:
        return None, ["No decodable image data was provided."]
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return None, ["Image exceeds the 15 MiB processing limit."]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as opened:
                image_format = str(opened.format or "unknown").upper()
                allowed = {"JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF"}
                if image_format not in allowed:
                    return None, ["Image file type is not supported."]
                original_size = tuple(opened.size)
                if min(original_size) < MIN_SIDE:
                    return None, [
                        "Image is too small to analyze reliably (minimum side is 16 px)."
                    ]
                if original_size[0] * original_size[1] > MAX_IMAGE_PIXELS:
                    return None, [
                        "Image pixel dimensions exceed the safe processing limit."
                    ]
                animated = bool(getattr(opened, "is_animated", False))
                compressed = _compression_estimate(opened)
                opened.seek(0)
                frame = ImageOps.exif_transpose(opened.copy())
                if frame.mode in {"RGBA", "LA"} or "transparency" in frame.info:
                    rgba = frame.convert("RGBA")
                    matte = Image.new("RGBA", rgba.size, "white")
                    matte.alpha_composite(rgba)
                    frame = matte.convert("RGB")
                else:
                    frame = frame.convert("RGB")
                if animated:
                    warnings_list.append(
                        "Animated image detected; only the first frame was analyzed."
                    )
                return DecodedImage(
                    frame, original_size, image_format, compressed, animated
                ), warnings_list
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        return None, ["Image bytes are corrupt or unsafe to decode."]


def _square_view(
    image: Image.Image, size: int, augment: bool, rng: random.Random
) -> Image.Image:
    """Resize/crop one image with optional post-processing augmentation."""
    image = image.copy()
    if augment:
        # Random resized crop, including crop-area and aspect-ratio changes.
        width, height = image.size
        scale = rng.uniform(0.68, 1.0)
        ratio = rng.uniform(0.82, 1.22)
        crop_w = min(width, max(1, int(min(width, height) * scale * ratio)))
        crop_h = min(height, max(1, int(min(width, height) * scale / ratio)))
        left = rng.randint(0, max(0, width - crop_w))
        top = rng.randint(0, max(0, height - crop_h))
        image = image.crop((left, top, left + crop_w, top + crop_h))
        if rng.random() < 0.5:
            image = ImageOps.mirror(image)
        operation = rng.choice(("jpeg", "blur", "resize", "noise", "none"))
        if operation == "jpeg":
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=rng.randint(55, 95))
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        elif operation == "blur":
            image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.2)))
        elif operation == "resize":
            small = max(24, int(min(image.size) * rng.uniform(0.3, 0.8)))
            image = image.resize((small, small), Image.Resampling.BILINEAR)
        elif operation == "noise":
            array = np.asarray(image, dtype=np.int16)
            noise = np.random.default_rng(rng.randrange(2**32)).normal(
                0, 4, array.shape
            )
            image = Image.fromarray(np.uint8(np.clip(array + noise, 0, 255)))
    else:
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
    return image.resize((size, size), Image.Resampling.BICUBIC).convert("RGB")


def image_tensor(
    image: Image.Image,
    size: int = INPUT_SIZE,
    augment: bool = False,
    seed: int = 0,
    mean: tuple[float, float, float] = MEAN,
    std: tuple[float, float, float] = STD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ImageNet-normalized RGB tensor and compact FFT energy branch."""
    rng = random.Random(seed)
    view = _square_view(image, size, augment, rng)
    array = np.asarray(view, dtype=np.float32) / 255.0
    spectrum = _frequency_descriptor(array)
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor, torch.from_numpy(spectrum)


def _frequency_descriptor(rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    """Summarize radial log-power spectrum for a small frequency branch."""
    luminance = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    power = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(luminance))) ** 2)
    height, width = power.shape
    yy, xx = np.ogrid[:height, :width]
    radius = np.sqrt((yy - height / 2) ** 2 + (xx - width / 2) ** 2)
    radius = radius / max(1.0, float(radius.max()))
    edges = np.linspace(0, 1, bins + 1)
    values = [
        float(power[(radius >= edges[i]) & (radius < edges[i + 1])].mean())
        for i in range(bins)
    ]
    descriptor = np.asarray(values, dtype=np.float32)
    return (descriptor - descriptor.mean()) / (descriptor.std() + 1e-5)


def spectrum_image(image: Image.Image) -> Image.Image:
    """Create a normalized grayscale FFT magnitude view for report figures."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = rgb.mean(axis=2)
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    magnitude = (magnitude - magnitude.min()) / max(
        1e-6, float(magnitude.max() - magnitude.min())
    )
    return Image.fromarray(np.uint8(magnitude * 255), mode="L")
