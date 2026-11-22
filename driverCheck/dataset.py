"""Loading the MRL Eye dataset and splitting it by subject.

MRL file names look like  s0001_01842_0_0_1_0_0_01.png  with fields
subject, image id, gender, glasses, eye state (0 closed / 1 open),
reflections, lighting, sensor. Only the subject and eye state are used here.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from driverCheck.model import prepare_gray

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
FOLDER_LABELS = {"awake": 1, "sleepy": 0}  # used only as a sanity check


class DatasetError(RuntimeError):
    """Raised when the dataset is missing or doesn't look as expected."""


@dataclass(frozen=True)
class Sample:
    path: Path
    subject: str
    label: int  # 0 = closed, 1 = open


def parse_mrl_filename(name: str) -> tuple[str, int] | None:
    """Return (subject, eye_state) from an MRL file name, or None."""
    parts = Path(name).stem.split("_")
    if len(parts) < 5 or not parts[0].startswith("s") or parts[4] not in ("0", "1"):
        return None
    return parts[0], int(parts[4])


def _folder_label(path: Path) -> int | None:
    for part in reversed(path.parts[:-1]):
        if part.lower() in FOLDER_LABELS:
            return FOLDER_LABELS[part.lower()]
    return None


def scan_samples(data_dir: Path | str) -> list[Sample]:
    """Find every labelled image under `data_dir`, ignoring any train/val/test folders."""
    root = Path(data_dir)
    if not root.is_dir():
        raise DatasetError(f"Dataset folder not found: {root}")

    samples: list[Sample] = []
    checked = mismatched = 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parsed = parse_mrl_filename(path.name)
        if parsed is None:
            continue
        subject, label = parsed
        folder_label = _folder_label(path)
        if folder_label is not None:
            checked += 1
            mismatched += folder_label != label
        samples.append(Sample(path, subject, label))

    if not samples:
        raise DatasetError(
            f"No MRL-style images (like s0001_00001_0_0_1_0_0_01.png) found in {root}."
        )
    if checked and mismatched / checked > 0.005:
        raise DatasetError(
            f"{mismatched} of {checked} images have a label that disagrees with "
            "their folder name (awake/sleepy). Check the eye-state field."
        )
    return samples


def split_by_subject(
    samples: list[Sample], val_subjects: int = 6, test_subjects: int = 5, seed: int = 42
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Split so that no person appears in more than one of train/val/test."""
    subjects = sorted({s.subject for s in samples})
    if len(subjects) <= val_subjects + test_subjects:
        raise DatasetError(f"Only {len(subjects)} subjects found; too few to split.")
    random.Random(seed).shuffle(subjects)
    test_set = set(subjects[:test_subjects])
    val_set = set(subjects[test_subjects:test_subjects + val_subjects])
    train, val, test = [], [], []
    for s in samples:
        (test if s.subject in test_set else val if s.subject in val_set else train).append(s)
    return train, val, test


def load_arrays(samples: list[Sample]) -> tuple[torch.Tensor, torch.Tensor]:
    """Read images into memory: uint8 tensor (N, 1, H, W) and int64 labels."""
    images, labels = [], []
    for i, s in enumerate(samples, 1):
        # imdecode + fromfile also works for paths with non-ASCII characters.
        gray = cv2.imdecode(np.fromfile(s.path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        images.append(prepare_gray(gray))
        labels.append(s.label)
        if i % 10000 == 0:
            print(f"  loaded {i}/{len(samples)} images")
    x = torch.from_numpy(np.stack(images)).unsqueeze(1)
    return x, torch.tensor(labels, dtype=torch.long)


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Random augmentation for a (N, 1, H, W) batch in [0, 1], done on-device.

    Rotation, scale, shift, and mirroring make the model robust to eye crops
    that are framed differently; brightness, contrast, blur, and noise help it
    bridge the gap between MRL's infrared images and an ordinary RGB webcam.
    """
    n, device = x.shape[0], x.device

    angle = (torch.rand(n, device=device) - 0.5) * 2 * math.radians(10)
    scale = 1.0 + (torch.rand(n, device=device) - 0.5) * 0.2
    shift = (torch.rand(n, 2, device=device) - 0.5) * 0.16
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos * flip, -sin, shift[:, 0]
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin * flip, cos, shift[:, 1]
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    contrast = 0.6 + torch.rand(n, 1, 1, 1, device=device) * 0.8
    brightness = (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.4
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + brightness

    blurred = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    x = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.3, blurred, x)
    x = x + torch.randn_like(x) * 0.03 * torch.rand(n, 1, 1, 1, device=device)
    return x.clamp(0.0, 1.0)
