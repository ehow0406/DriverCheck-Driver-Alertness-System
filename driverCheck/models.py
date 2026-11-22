"""Locating and downloading the model files DriverCheck needs."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

FACE_MODEL_NAME = "face_landmarker.task"
EYE_MODEL_NAME = "eye_state.pt"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


class ModelError(RuntimeError):
    """Raised when a required model file is missing and can't be downloaded."""


def models_dir() -> Path:
    """The `models/` folder at the project root (created on demand)."""
    directory = Path(__file__).resolve().parent.parent / "models"
    directory.mkdir(exist_ok=True)
    return directory


def ensure_face_model() -> Path:
    """Return the path to the face landmarker model, downloading it if needed."""
    path = models_dir() / FACE_MODEL_NAME
    if path.is_file():
        return path

    print(f"Downloading face model to {path} ...")
    partial = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(FACE_MODEL_URL, partial)
        partial.replace(path)
    except (urllib.error.URLError, OSError) as err:
        partial.unlink(missing_ok=True)
        raise ModelError(
            f"Could not download the face model ({err}).\n"
            f"Download it manually from:\n  {FACE_MODEL_URL}\n"
            f"and save it as:\n  {path}"
        ) from err
    return path