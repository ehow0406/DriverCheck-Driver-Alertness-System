"""A single frame source for both live webcams and video files.

The rest of the application reads frames through `FrameSource` and never needs
to know whether they come from a camera or a recorded file, which also makes
the pipeline testable without any hardware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from driverCheck.camera import CameraError, open_camera


class FrameSourceError(CameraError):
    """Raised when a video file or camera cannot be used as a frame source."""


@dataclass(frozen=True)
class Frame:
    image: np.ndarray   # BGR, as produced by OpenCV
    timestamp_ms: int   # strictly increasing within one source


class FrameSource:
    """Read frames from a webcam (`camera`) or a video file (`video`)."""

    def __init__(self, camera: int | None = None, video: Path | str | None = None):
        self._count = 0
        if video is not None:
            path = Path(video)
            if not path.is_file():
                raise FrameSourceError(f"Video file not found: {path}")
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                cap.release()
                raise FrameSourceError(f"Could not open video file: {path}")
            self._live = False
            self._frame_ms = 1000.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        else:
            cap = open_camera(camera)
            self._live = True
            self._frame_ms = 0.0
        self._cap = cap
        self._start = time.monotonic()

    @property
    def is_live(self) -> bool:
        return self._live

    def read(self) -> Frame | None:
        """Return the next frame, or None when the source has ended."""
        ok, image = self._cap.read()
        if not ok or image is None:
            return None
        if self._live:
            timestamp = int((time.monotonic() - self._start) * 1000)
        else:
            timestamp = int(self._count * self._frame_ms)
        self._count += 1
        return Frame(image=image, timestamp_ms=timestamp)

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()