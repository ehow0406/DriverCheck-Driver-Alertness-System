"""DriverCheck: a driver alertness monitoring system."""

import os
import platform
from pathlib import Path

__version__ = "0.1.0"


def _configure_qt_on_linux() -> None:
    if platform.system() != "Linux":
        return

    if os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
        # Qt's bundled build warns whenever it sees a Wayland session, even
        # though we've chosen xcb on purpose. Changing this only affects our
        # own process, not the desktop session.
        if os.environ.get("XDG_SESSION_TYPE") == "wayland":
            os.environ["XDG_SESSION_TYPE"] = "x11"

    # The pip build of OpenCV sets QT_QPA_FONTDIR to its own empty font
    # folder while it is imported, so import it first and override afterwards.
    import cv2  # noqa: F401

    candidates = (
        "/usr/share/fonts/dejavu-sans-fonts",  # Fedora
        "/usr/share/fonts/truetype/dejavu",    # Ubuntu / Debian
        "/usr/share/fonts",                    # generic fallback
    )
    for directory in candidates:
        if Path(directory).is_dir():
            os.environ["QT_QPA_FONTDIR"] = directory
            break


_configure_qt_on_linux()