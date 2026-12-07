"""Image validation, preprocessing, and packaged predictor edge-case tests."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from ml.image.pipeline import MAX_IMAGE_BYTES, decode_image
from ml.image.predictor import ImagePredictor
from ml.image.train import split_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_image_split_has_seen_generators_only_in_train_and_disjoint_paths() -> None:
    manifest = pd.read_csv(ROOT / "results/tables/image_manifest.csv")
    train, validation, in_distribution, cross_generator = split_manifest(manifest)
    assert set(train.generator[train.label == "ai"]) == {"ADM", "BigGAN", "GLIDE"}
    assert set(cross_generator.generator[cross_generator.label == "ai"]) == {"Midjourney"}
    partitions = [set(part.path) for part in (train, validation, in_distribution, cross_generator)]
    assert all(not left & right for i, left in enumerate(partitions) for right in partitions[i + 1 :])
    assert train.label.value_counts().to_dict() == {"ai": 600, "real": 600}


@pytest.fixture(scope="module")
def predictor() -> ImagePredictor:
    return ImagePredictor(ROOT / "ml/image/artifacts/image_detector.pt")


def _encoded(image: Image.Image, format_name: str = "PNG") -> bytes:
    output = io.BytesIO()
    image.save(output, format=format_name)
    return output.getvalue()


def test_sample_real_and_ai_images_are_inferable(predictor: ImagePredictor) -> None:
    manifest = pd.read_csv(ROOT / "results/tables/image_manifest.csv")
    examples = [
        manifest[(manifest.label == "real") & (manifest.split == "train")].iloc[0],
        manifest[(manifest.label == "ai") & (manifest.generator == "ADM")].iloc[0],
    ]
    for example in examples:
        result = predictor.predict((ROOT / example.path).read_bytes())
        assert 0 <= result["ai_probability"] <= 1
        assert result["ai_probability"] + result["real_probability"] == pytest.approx(
            1.0
        )
        assert result["assessment"] in {
            "Likely AI-generated",
            "Uncertain",
            "Likely real",
        }
        assert result["confidence_level"] in {"Low", "Medium", "High"}
        assert result["heatmap_png_base64"]
        assert "unseen generators may be missed" in " ".join(result["warnings"]).lower()


def test_corrupt_tiny_and_oversized_inputs_return_uncertain(
    predictor: ImagePredictor,
) -> None:
    tiny = _encoded(Image.new("RGB", (8, 8), "white"))
    for payload in (b"not an image", tiny, b"0" * (MAX_IMAGE_BYTES + 1)):
        result = predictor.predict(payload)
        assert result["assessment"] == "Uncertain"
        assert result["confidence_level"] == "Low"
        assert result["heatmap_png_base64"] is None
        assert result["warnings"]


def test_png_with_alpha_is_composited_to_rgb(predictor: ImagePredictor) -> None:
    alpha_png = _encoded(Image.new("RGBA", (160, 160), (230, 65, 15, 100)))
    decoded, warnings = decode_image(alpha_png)
    assert decoded is not None
    assert decoded.image.mode == "RGB"
    assert not warnings
    result = predictor.predict(alpha_png)
    assert result["heatmap_png_base64"]


def test_animated_gif_uses_first_frame_and_flags_it(predictor: ImagePredictor) -> None:
    first = Image.new("RGB", (160, 160), "white")
    second = Image.new("RGB", (160, 160), "black")
    output = io.BytesIO()
    first.save(
        output,
        format="GIF",
        save_all=True,
        append_images=[second],
        duration=100,
        loop=0,
    )
    payload = output.getvalue()
    decoded, warnings = decode_image(payload)
    assert decoded is not None and decoded.animated
    assert any("first frame" in warning.lower() for warning in warnings)
    result = predictor.predict(payload)
    assert any("first frame" in warning.lower() for warning in result["warnings"])


def test_low_resolution_or_heavy_compression_sets_unseen_generator_caution(
    predictor: ImagePredictor,
) -> None:
    small = _encoded(Image.new("RGB", (64, 64), "gray"))
    result = predictor.predict(small)
    assert result["quality_flags"]["resolution"] == "low"
    assert result["quality_flags"]["unseen_generators_may_be_missed"] is True
