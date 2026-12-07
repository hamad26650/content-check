"""Privacy-preserving general-image AI probability inference."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from ml.image.models import ImageClassifier, build_encoder, build_head, gradcam_layer
from ml.image.pipeline import INPUT_SIZE, decode_image, image_tensor


class ImagePredictor:
    """Load one packaged model and score any decodable image subject offline."""

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        path = (
            Path(artifact_path)
            if artifact_path
            else Path(__file__).parent / "artifacts/image_detector.pt"
        )
        if not path.exists():
            raise FileNotFoundError(f"Image model artifact not found: {path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        try:
            checkpoint: dict[str, Any] = torch.load(
                path, map_location="cpu", weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
        self.name = str(checkpoint["model_name"])
        encoder, width = build_encoder(
            self.name, pretrained=False, config_dict=checkpoint.get("encoder_config")
        )
        if self.name.endswith("_fft"):
            width += 16
        head = build_head(width)
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        head.load_state_dict(checkpoint["head_state_dict"])
        self.model = ImageClassifier(
            encoder, head, self.name, bool(checkpoint.get("fft_branch"))
        )
        self.model.to(self.device).eval()
        self.temperature = float(checkpoint["temperature"])
        self.thresholds = checkpoint["thresholds"]

    def _tensor(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (0.5, 0.5, 0.5) if self.name == "vit_tiny" else (0.485, 0.456, 0.406)
        std = (0.5, 0.5, 0.5) if self.name == "vit_tiny" else (0.229, 0.224, 0.225)
        tensor, spectrum = image_tensor(image, INPUT_SIZE, mean=mean, std=std)
        return tensor.unsqueeze(0).to(self.device), spectrum.unsqueeze(0).to(
            self.device
        )

    def _heatmap(
        self, image: Image.Image, tensor: torch.Tensor, spectrum: torch.Tensor
    ) -> str:
        layer = gradcam_layer(self.model)
        self.model.zero_grad(set_to_none=True)
        if layer is not None:
            capture: dict[str, torch.Tensor] = {}

            def capture_activation(
                module: torch.nn.Module,
                inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
            ) -> None:
                del module, inputs
                capture["activation"] = output
                output.register_hook(
                    lambda gradient: capture.__setitem__("gradient", gradient)
                )

            hook = layer.register_forward_hook(capture_activation)
            differentiable = tensor.detach().requires_grad_(True)
            features = self.model.encoder(differentiable)
            if self.model.fft_branch:
                features = torch.cat((features, spectrum), dim=1)
            logits = self.model.head(features)
            logits[:, 1].sum().backward()
            hook.remove()
            activation = capture["activation"].detach()
            gradient = capture["gradient"].detach()
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heat = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        else:
            output = self.model.encoder(
                pixel_values=tensor, output_attentions=True, return_dict=True
            )
            attention = output.attentions[-1].mean(dim=1)[:, 0, 1:]
            side = int(np.sqrt(attention.shape[-1]))
            heat = attention[:, : side * side].reshape(1, 1, side, side)
        heat = functional.interpolate(
            heat, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False
        )[0, 0]
        heat = heat.detach().cpu().numpy()
        heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
        source = image.copy()
        side = min(source.size)
        left, top = (source.width - side) // 2, (source.height - side) // 2
        source = (
            source.crop((left, top, left + side, top + side))
            .resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
            .convert("RGBA")
        )
        overlay = np.zeros((INPUT_SIZE, INPUT_SIZE, 4), dtype=np.uint8)
        overlay[..., 0], overlay[..., 1], overlay[..., 2] = 232, 66, 15
        overlay[..., 3] = np.uint8(heat * 125)
        result = Image.alpha_composite(
            source, Image.fromarray(overlay, mode="RGBA")
        ).convert("RGB")
        output_buffer = io.BytesIO()
        result.save(output_buffer, format="PNG")
        return base64.b64encode(output_buffer.getvalue()).decode("ascii")

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        """Return calibrated class probabilities, quality flags, and a heatmap."""
        decoded, warnings_list = decode_image(image_bytes)
        if decoded is None:
            return {
                "ai_probability": 0.5,
                "real_probability": 0.5,
                "assessment": "Uncertain",
                "confidence_level": "Low",
                "heatmap_png_base64": None,
                "warnings": warnings_list
                + ["No reliable image assessment could be made."],
                "quality_flags": {
                    "resolution": "unknown",
                    "compression_estimate": "unknown",
                    "unseen_generators_may_be_missed": False,
                },
            }
        tensor, spectrum = self._tensor(decoded.image)
        with torch.no_grad():
            logits = self.model(tensor, spectrum) / self.temperature
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        ai_probability = float(probabilities[1])
        if ai_probability >= self.thresholds["likely_ai_min_ai_probability"]:
            assessment = "Likely AI-generated"
        elif ai_probability <= self.thresholds["likely_real_max_ai_probability"]:
            assessment = "Likely real"
        else:
            assessment = "Uncertain"
        confidence = max(probabilities)
        confidence_level = (
            "High" if confidence >= 0.85 else "Medium" if confidence >= 0.65 else "Low"
        )
        low_resolution = min(decoded.original_size) < 128
        heavily_compressed = decoded.compression_estimate == "high"
        unseen_caution = low_resolution or heavily_compressed
        if low_resolution:
            warnings_list.append(
                "Low-resolution input may conceal image-generation artifacts."
            )
        if heavily_compressed:
            warnings_list.append(
                "Strong JPEG compression may conceal image-generation artifacts."
            )
        if unseen_caution:
            warnings_list.append(
                "Caution: unseen generators may be missed, especially after strong compression or at low resolution."
            )
        warnings_list.append(
            "This is a probabilistic visual assessment, not a forensic certification; unseen generators may be missed."
        )
        heatmap = self._heatmap(decoded.image, tensor, spectrum)
        return {
            "ai_probability": ai_probability,
            "real_probability": float(probabilities[0]),
            "assessment": assessment,
            "confidence_level": confidence_level,
            "heatmap_png_base64": heatmap,
            "warnings": warnings_list,
            "quality_flags": {
                "resolution": "low" if low_resolution else "standard",
                "compression_estimate": decoded.compression_estimate,
                "unseen_generators_may_be_missed": unseen_caution,
            },
        }
