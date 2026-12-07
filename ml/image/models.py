"""Frozen general-purpose visual encoders and compact trainable heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def build_encoder(
    name: str, pretrained: bool = True, config_dict: dict[str, Any] | None = None
) -> tuple[nn.Module, int]:
    """Construct a requested pretrained encoder and report its feature width."""
    if name in {"resnet18", "resnet18_fft"}:
        from torchvision.models import ResNet18_Weights, resnet18

        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        encoder.fc = nn.Identity()
        dimension = 512
    elif name == "efficientnet_b0":
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        encoder = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        encoder.classifier = nn.Identity()
        dimension = 1280
    elif name == "vit_tiny":
        from transformers import ViTConfig, ViTModel

        if pretrained:
            encoder = ViTModel.from_pretrained("facebook/deit-tiny-patch16-224")
        else:
            if config_dict is None:
                raise ValueError(
                    "A saved ViT configuration is required to load this artifact."
                )
            encoder = ViTModel(ViTConfig.from_dict(config_dict))
        dimension = int(encoder.config.hidden_size)
    else:
        raise ValueError(f"Unknown image encoder: {name}")
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return encoder, dimension


def encode_features(encoder: nn.Module, name: str, batch: torch.Tensor) -> torch.Tensor:
    """Run image tensor batches through a frozen CNN or ViT encoder."""
    with torch.no_grad():
        if name == "vit_tiny":
            return encoder(pixel_values=batch, return_dict=True).last_hidden_state[:, 0]
        return encoder(batch)


def build_head(input_width: int) -> nn.Module:
    """Build a small regularized two-class MLP head."""
    return nn.Sequential(
        nn.LayerNorm(input_width),
        nn.Dropout(0.25),
        nn.Linear(input_width, 128),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(128, 2),
    )


class ImageClassifier(nn.Module):
    """Frozen visual encoder with a learned linear/MLP classification head."""

    def __init__(
        self, encoder: nn.Module, head: nn.Module, name: str, fft_branch: bool = False
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.name = name
        self.fft_branch = fft_branch

    def forward(
        self, images: torch.Tensor, spectrum: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = encode_features(self.encoder, self.name, images)
        if self.fft_branch:
            if spectrum is None:
                raise ValueError("This model requires FFT spectrum features.")
            features = torch.cat([features, spectrum], dim=1)
        return self.head(features)


def gradcam_layer(model: ImageClassifier) -> nn.Module | None:
    """Return the last convolutional block for Grad-CAM, if available."""
    if model.name.startswith("resnet18"):
        return model.encoder.layer4[-1]
    if model.name == "efficientnet_b0":
        return model.encoder.features[-1]
    return None
