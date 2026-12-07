"""Safe, in-memory validation of user-supplied image uploads."""

from __future__ import annotations

import io
import re
import warnings
from pathlib import PurePath

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF"}
MIME_FORMATS = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
    "image/gif": "GIF",
    "image/bmp": "BMP",
    "image/tiff": "TIFF",
}


def sanitize_filename(filename: str | None) -> str:
    """Reduce a client filename to a printable basename; never use it as a path."""
    basename = PurePath((filename or "upload").replace("\\", "/")).name
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", basename).strip("._")
    return safe[:120] or "upload"


def validate_image_bytes(
    data: bytes, content_type: str | None = None
) -> tuple[str, tuple[int, int]]:
    """Sniff actual image format, check MIME agreement, dimensions, and decoding."""
    if not data:
        raise HTTPException(
            status_code=400,
            detail={"code": "EMPTY_FILE", "message": "Image upload is empty."},
        )
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "FILE_TOO_LARGE",
                "message": "Image exceeds the 15 MiB limit.",
            },
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                actual = str(image.format or "").upper()
                size = tuple(image.size)
                if actual not in ALLOWED_FORMATS:
                    raise HTTPException(
                        status_code=415,
                        detail={
                            "code": "UNSUPPORTED_IMAGE",
                            "message": "The content is not a supported image format.",
                        },
                    )
                if size[0] <= 0 or size[1] <= 0 or size[0] * size[1] > MAX_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "code": "PIXEL_LIMIT",
                            "message": "Image dimensions exceed the safe processing limit.",
                        },
                    )
                expected = MIME_FORMATS.get(
                    (content_type or "").split(";", 1)[0].strip().lower()
                )
                if expected is not None and expected != actual:
                    raise HTTPException(
                        status_code=415,
                        detail={
                            "code": "MIME_MISMATCH",
                            "message": "Declared media type does not match the detected image content.",
                        },
                    )
                if content_type and content_type.lower().startswith("text/"):
                    raise HTTPException(
                        status_code=415,
                        detail={
                            "code": "MIME_MISMATCH",
                            "message": "Text media types cannot be used for image input.",
                        },
                    )
                image.seek(0)
                image.load()
                image = ImageOps.exif_transpose(image)
                if min(image.size) < 16:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "IMAGE_TOO_SMALL",
                            "message": "Image is too small to analyze reliably.",
                        },
                    )
                return actual, tuple(image.size)
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "PIXEL_LIMIT",
                "message": "Image exceeds the safe pixel processing limit.",
            },
        ) from exc
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_IMAGE",
                "message": "Image bytes are corrupt or unsafe to decode.",
            },
        ) from exc


async def read_image_upload(upload: UploadFile) -> tuple[bytes, str]:
    """Read a bounded upload then close the framework temporary file immediately."""
    name = sanitize_filename(upload.filename)
    try:
        content = await upload.read(MAX_IMAGE_BYTES + 1)
    finally:
        await upload.close()
    validate_image_bytes(content, upload.content_type)
    return content, name
