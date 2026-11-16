"""Camera discovery and access.

All OS-specific webcam behaviour lives in this module so the rest of the
application never has to care whether it runs on Windows or Linux.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import cv2


class CameraError(RuntimeError):
    """Raised when no usable camera can be opened."""


@dataclass(frozen=True)
class CameraInfo:
    index: int
    width: int
    height: int


def _silence_opencv_logs() -> None:
    """Hide OpenCV's noisy 'can't open camera' warnings while probing."""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:  # very old OpenCV builds
        pass


_silence_opencv_logs()


def preferred_backend() -> int:
    """Pick the capture backend that works best on this OS."""
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW  # opens much faster than the default MSMF
    if system == "Linux":
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def _open(index: int) -> cv2.VideoCapture:
    """Open a camera with the preferred backend for this OS.

    Windows and Linux have reliable backends, so there is no fallback there:
    falling back to CAP_ANY makes OpenCV try FFmpeg, which prints a harmless
    but confusing warning on every index that doesn't exist.
    """
    return cv2.VideoCapture(index, preferred_backend())


def _can_read_frame(cap: cv2.VideoCapture, attempts: int = 5) -> bool:
    """The first frames from a webcam are often empty, so try a few times."""
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True
    return False


def probe_camera(index: int) -> CameraInfo | None:
    """Return details about camera `index`, or None if it isn't usable.

    A camera only counts if it opens AND delivers a frame. On Linux a single
    webcam often exposes several /dev/video* nodes, and some are metadata-only,
    so merely opening a device is not proof that it is a real camera.
    """
    cap = _open(index)
    try:
        if not cap.isOpened() or not _can_read_frame(cap):
            return None
        return CameraInfo(
            index=index,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def list_cameras(max_index: int = 10) -> list[CameraInfo]:
    """Probe indices 0..max_index-1 and return every working camera."""
    found = []
    for index in range(max_index):
        info = probe_camera(index)
        if info is not None:
            found.append(info)
    return found


def open_camera(index: int | None = None) -> cv2.VideoCapture:
    """Open a camera and return the capture object (caller must release it).

    If `index` is None, the first working camera is used.
    """
    if index is None:
        cameras = list_cameras()
        if not cameras:
            raise CameraError(
                "No working camera found. Check that it is connected, not in "
                "use by another app, and that you have permission to use it."
            )
        index = cameras[0].index

    cap = _open(index)
    if not cap.isOpened() or not _can_read_frame(cap):
        cap.release()
        raise CameraError(f"Could not open camera at index {index}.")
    return cap