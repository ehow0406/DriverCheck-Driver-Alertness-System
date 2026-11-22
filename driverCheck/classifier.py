"""Run the trained eye-state model on eye crops from the live pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from driverCheck.model import load_model, prepare_gray
from driverCheck.models import EYE_MODEL_NAME, ModelError, models_dir


class EyeClassifier:
    """Wraps a trained model: give it BGR eye crops, get back P(eye is open)."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        path = Path(model_path) if model_path else models_dir() / EYE_MODEL_NAME
        if not path.is_file():
            raise ModelError(
                f"Eye-state model not found: {path}\n"
                "Train one with `python main.py train --data-dir <folder>`, "
                "or pull the trained model from the repository."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.checkpoint = load_model(path, str(self.device))

    def predict_open(self, crops: list[np.ndarray | None]) -> list[float | None]:
        """Return P(open) for each crop, or None where a crop is missing or empty."""
        results: list[float | None] = [None] * len(crops)
        tensors, positions = [], []
        for i, crop in enumerate(crops):
            if crop is None or crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            tensors.append(torch.from_numpy(prepare_gray(gray)))
            positions.append(i)
        if not tensors:
            return results

        batch = torch.stack(tensors).unsqueeze(1).float().div(255.0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.model(batch), dim=1)[:, 1].cpu().tolist()
        for i, p in zip(positions, probs):
            results[i] = p
        return results