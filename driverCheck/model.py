"""The eye-state classifier: a small CNN that decides open vs. closed.

Training and live monitoring both import this module, so the architecture and
preprocessing can't drift apart between them. Normalisation lives inside the
model, which means a saved checkpoint is self-contained.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

IMG_SIZE = 96                    # eye crops are resized to IMG_SIZE x IMG_SIZE
LABELS = ("closed", "open")      # index 0 = closed, 1 = open (same as MRL Eye)
ARCH = "mobilenet_v3_small"


def prepare_gray(gray: np.ndarray) -> np.ndarray:
    """Resize a single-channel uint8 eye image to the model's input size."""
    return cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


class EyeStateNet(nn.Module):
    """Input: (N, 1, H, W) grayscale floats in [0, 1]. Output: 2 logits."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, len(LABELS))
        # ImageNet statistics, because the backbone was pretrained on ImageNet.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.expand(-1, 3, -1, -1)          # gray -> 3 channels for the backbone
        x = (x - self.mean) / self.std
        return self.backbone(x)


def save_checkpoint(model: EyeStateNet, path: Path, metrics: dict) -> None:
    """Save weights plus the settings needed to rebuild the same pipeline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": ARCH,
            "img_size": IMG_SIZE,
            "labels": list(LABELS),
            "state_dict": model.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_model(path: Path, device: str = "cpu") -> tuple[EyeStateNet, dict]:
    """Load a checkpoint on any machine (GPU-trained models open on CPU)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("arch") != ARCH:
        raise ValueError(f"{path} was not saved by this version of DriverCheck.")
    model = EyeStateNet(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint