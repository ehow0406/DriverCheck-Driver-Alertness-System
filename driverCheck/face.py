"""Face and eye localisation using MediaPipe's Face Landmarker."""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from driverCheck.models import ensure_face_model

# Landmark indices (of the 468-point face mesh) around each eye's outline.
RIGHT_EYE_POINTS = (33, 160, 158, 133, 153, 144)
LEFT_EYE_POINTS = (362, 385, 387, 263, 373, 380)

# Crop side length as a multiple of the eye's width, so the crop includes
# the eyelids and a little surrounding skin.
EYE_CROP_SCALE = 1.5

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class EyeRegion:
    box: Box

    def crop(self, image: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = self.box
        return image[y1:y2, x1:x2]


@dataclass(frozen=True)
class FaceResult:
    face_box: Box
    left_eye: EyeRegion
    right_eye: EyeRegion


def _eye_region(landmarks, indices, width: int, height: int) -> EyeRegion:
    xs = [landmarks[i].x * width for i in indices]
    ys = [landmarks[i].y * height for i in indices]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), 1.0) * EYE_CROP_SCALE
    x1 = int(max(cx - side / 2, 0))
    y1 = int(max(cy - side / 2, 0))
    x2 = int(min(cx + side / 2, width))
    y2 = int(min(cy + side / 2, height))
    return EyeRegion(box=(x1, y1, x2, y2))


@contextlib.contextmanager
def _quiet_native_stderr():
    """Hide MediaPipe's C++ startup logging, which bypasses Python logging."""
    try:
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, ValueError, OSError):
        yield
        return
    sys.stderr.flush()
    saved = os.dup(stderr_fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, stderr_fd)
        yield
    finally:
        os.dup2(saved, stderr_fd)
        os.close(saved)
        os.close(devnull)


class FaceDetector:
    """Finds one face per frame and returns boxes for the face and both eyes."""

    def __init__(self) -> None:
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(ensure_face_model())
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
        )
        with _quiet_native_stderr():
            self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp = -1

    def detect(self, image_bgr: np.ndarray, timestamp_ms: int) -> FaceResult | None:
        """Return the face and eye regions, or None if no face is visible."""
        # MediaPipe requires strictly increasing timestamps in video mode.
        timestamp_ms = max(timestamp_ms, self._last_timestamp + 1)
        self._last_timestamp = timestamp_ms

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        height, width = image_bgr.shape[:2]
        xs = [p.x * width for p in landmarks]
        ys = [p.y * height for p in landmarks]
        face_box = (
            int(max(min(xs), 0)), int(max(min(ys), 0)),
            int(min(max(xs), width)), int(min(max(ys), height)),
        )
        return FaceResult(
            face_box=face_box,
            left_eye=_eye_region(landmarks, LEFT_EYE_POINTS, width, height),
            right_eye=_eye_region(landmarks, RIGHT_EYE_POINTS, width, height),
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()