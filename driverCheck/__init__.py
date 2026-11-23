"""DriverCheck: a driver alertness monitoring system."""

import os
import platform
from pathlib import Path

__version__ = "0.1.0"


def _configure_qt_on_linux() -> None:
    """Quiet the Qt library bundled with OpenCV's pip wheel on Linux.

    This must run before any window is created. The package __init__ always
    executes before any DriverCheck module, so it is a safe place for it.

    - The bundled Qt only has the X11 ("xcb") plugin, so request it explicitly
      (it runs through XWayland on Wayland desktops).
    - Qt warns whenever it sees a Wayland session, even though we chose xcb on
      purpose, so tell our own process it is an X11 session. This does not
      affect the desktop or any other app.
    - The wheel ships no fonts, and OpenCV sets QT_QPA_FONTDIR to its own empty
      folder while it is imported, so import it first and override afterwards.
    """
    if platform.system() != "Linux":
        return

    if os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
        if os.environ.get("XDG_SESSION_TYPE") == "wayland":
            os.environ["XDG_SESSION_TYPE"] = "x11"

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