"""
On-screen drawing for the live commands.

Overlays (boxes, labels, the HUD) are drawn AFTER the camera picture has been
scaled to the window, at the window's real resolution, so text stays sharp at
any window size. All text sits on a semi-transparent dark panel so it is
readable on any background.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
STATE_COLORS = {          # BGR
    "ALERT": (0, 200, 0),
    "WARNING": (0, 165, 255),
    "CRITICAL": (50, 50, 255),
}

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 in camera-frame pixels

@dataclass(frozen=True)
class Layout:
    """Where the camera picture sits in the window, and how big to draw things.

    The default is the identity: drawing straight onto a native camera frame.
    """

    scale: float = 1.0   # camera-frame pixels -> window pixels
    left: int = 0        # position of the picture's top-left corner in the window
    top: int = 0
    ui: float = 1.0      # size multiplier for text, line widths, and panels

    def px(self, n: float) -> int:
        """A size in pixels, scaled for the window (never less than 1)."""
        return max(1, int(round(n * self.ui)))

    def box(self, box: Box) -> Box:
        x1, y1, x2, y2 = box
        return (int(round(self.left + x1 * self.scale)), int(round(self.top + y1 * self.scale)),
                int(round(self.left + x2 * self.scale)), int(round(self.top + y2 * self.scale)))

def _panel(image, x1, y1, x2, y2, fill=(0, 0, 0), alpha=0.65) -> None:
    """Blend a solid rectangle over the image (clipped to the image bounds)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return
    region = image[y1:y2, x1:x2]
    solid = region.copy()
    solid[:] = fill
    image[y1:y2, x1:x2] = cv2.addWeighted(region, 1 - alpha, solid, alpha, 0)

def _label(image, text, origin, scale, color, thickness=1, pad=4,
           fill=(0, 0, 0), alpha=0.65) -> None:
    """Text (origin = bottom-left corner) on its own translucent panel."""
    (w, h), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = origin
    _panel(image, x - pad, y - h - pad, x + w + pad, y + baseline + pad, fill, alpha)
    cv2.putText(image, text, origin, FONT, scale, color, thickness, cv2.LINE_AA)

def draw_eye(image, box, p_open, align: str = "left", layout: Layout | None = None) -> None:
    """Draw an eye box, green if open and red if closed, with the confidence.

    `align="right"` ends the label at the box's right edge, so the labels of two
    neighbouring eyes grow apart instead of overlapping.
    """
    lay = layout or Layout()
    x1, y1, x2, y2 = lay.box(box)
    if p_open is None:
        color, text = (160, 160, 160), "?"
    elif p_open >= 0.5:
        color, text = (0, 255, 0), f"open {p_open:.0%}"
    else:
        color, text = (60, 60, 255), f"closed {1 - p_open:.0%}"
    cv2.rectangle(image, (x1, y1), (x2, y2), color, lay.px(2))
    scale, thickness = 0.5 * lay.ui, lay.px(1)
    text_x = x1
    if align == "right":
        text_x = x2 - cv2.getTextSize(text, FONT, scale, thickness)[0][0]
    _label(image, text, (text_x, max(y1 - lay.px(8), lay.px(16))), scale, color,
           thickness, pad=lay.px(3))

def draw_face_box(image, box, layout: Layout | None = None) -> None:
    lay = layout or Layout()
    x1, y1, x2, y2 = lay.box(box)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 200, 0), lay.px(2))

def draw_no_face(image, layout: Layout | None = None) -> None:
    lay = layout or Layout()
    _label(image, "No face found", (lay.px(10), image.shape[0] - lay.px(14)),
           0.7 * lay.ui, (60, 60, 255), lay.px(2), pad=lay.px(6))

def draw_hud(image, state: str, perclos: float | None, closed_s: float, t_s: float,
             reason: str = "", layout: Layout | None = None) -> None:
    """Alert state, PERCLOS, closure time, and why; flashes a banner when critical."""
    lay = layout or Layout()
    color = STATE_COLORS[state]
    shown = "warming up..." if perclos is None else f"{perclos:.0%}"
    lines = [
        (state, 34, 1.0, color, 2),
        (f"PERCLOS: {shown}", 62, 0.6, WHITE, 1),
        (f"Eyes closed: {closed_s:.1f}s", 86, 0.6, WHITE, 1),
    ]
    if reason and state != "ALERT":
        lines.append((f"Why: {reason}", 110, 0.55, WHITE, 1))

    width = max(cv2.getTextSize(text, FONT, scale * lay.ui, lay.px(thickness))[0][0]
                for text, _, scale, _, thickness in lines)
    height = lay.px(98 + (24 if len(lines) > 3 else 0))
    _panel(image, lay.left, lay.top, lay.left + width + lay.px(24), lay.top + height)
    for text, dy, scale, text_color, thickness in lines:
        cv2.putText(image, text, (lay.left + lay.px(10), lay.top + lay.px(dy)), FONT,
                    scale * lay.ui, text_color, lay.px(thickness), cv2.LINE_AA)

    if state == "CRITICAL" and int(t_s * 2) % 2 == 0:
        h, w = image.shape[:2]
        cv2.rectangle(image, (0, 0), (w - 1, h - 1), color, lay.px(12))
        _label(image, "WAKE UP!", (w // 2 - lay.px(110), h - lay.px(30)), 1.4 * lay.ui,
               WHITE, lay.px(3), pad=lay.px(12), fill=(0, 0, 220), alpha=0.85)

# ---- scaling the picture to the window ----------------------------------------------
def letterbox(image, win_w: int, win_h: int):
    """Scale `image` to fit a win_w x win_h window, keeping its proportions.

    Returns (canvas, layout). Black bars fill whatever space is left, so resizing
    the window never stretches the picture. The canvas is exactly win_h x win_w.
    If the window isn't ready (or is minimised), the image is returned unchanged.
    """
    h, w = image.shape[:2]
    if win_w < 2 or win_h < 2:
        return image, Layout()
    scale = min(win_w / w, win_h / h)
    new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)
    if (new_w, new_h) != (w, h):
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        image = cv2.resize(image, (new_w, new_h), interpolation=method)
    top, left = (win_h - new_h) // 2, (win_w - new_w) // 2
    canvas = cv2.copyMakeBorder(image, top, win_h - new_h - top, left, win_w - new_w - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return canvas, Layout(scale=new_w / w, left=left, top=top,
                          ui=min(max(scale, 0.75), 3.5))

def fit_to_window(image, win_w: int, win_h: int):
    """The scaled picture on its own, without any overlays."""
    return letterbox(image, win_w, win_h)[0]

# ---- what to draw, and drawing it ----------------------------------------------------
@dataclass(frozen=True)
class Snapshot:
    """Everything needed to draw one frame: the raw picture plus the numbers to show."""

    image: object                      # BGR camera frame with nothing drawn on it
    face_box: Box | None
    eyes: tuple                        # ((box, p_open, label_align), ...)
    state: str
    perclos: float | None
    closed_s: float
    t_s: float
    reason: str = ""

def render(snapshot: Snapshot, win_w: int = 0, win_h: int = 0):
    """Scale the picture to the window, then draw the overlays at that resolution."""
    canvas, lay = letterbox(snapshot.image, win_w, win_h)
    if canvas is snapshot.image:
        canvas = canvas.copy()          # never draw on the stored frame
    if snapshot.face_box is not None:
        draw_face_box(canvas, snapshot.face_box, lay)
        for box, p_open, align in snapshot.eyes:
            draw_eye(canvas, box, p_open, align, lay)
    else:
        draw_no_face(canvas, lay)
    draw_hud(canvas, snapshot.state, snapshot.perclos, snapshot.closed_s,
             snapshot.t_s, snapshot.reason, lay)
    return canvas

class DisplayWindow:
    """
    A preview window that can be resized freely or switched to fullscreen.

    The window itself is only created on the first call to `show` or `show_snapshot`.
    """

    def __init__(self, title: str) -> None:
        self.title = title
        self._created = False
        self._fullscreen = False
        self._last: Snapshot | None = None
        self._last_size = (0, 0)

    def _create(self) -> None:
        if not self._created:
            # Linux (Qt) windows keep the shown picture's aspect ratio by default and
            # report that picture's size as the window size, so the picture we draw
            # would never adapt to the real window. FREERATIO makes it report the real
            # size, and GUI_NORMAL drops Qt's toolbar and status line. Windows ignores
            # both flags.
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO
                            | cv2.WINDOW_GUI_NORMAL)
            self._created = True

    def _window_size(self) -> tuple[int, int]:
        try:
            _, _, w, h = cv2.getWindowImageRect(self.title)
        except cv2.error:
            return (0, 0)
        return (w, h)

    def show(self, image) -> None:
        """Show a finished picture, scaled to fit (overlays already drawn on it)."""
        self._create()
        cv2.imshow(self.title, fit_to_window(image, *self._window_size()))

    def show_snapshot(self, snapshot: Snapshot) -> None:
        """Draw a snapshot at the window's current size, so text is sharp."""
        self._create()
        self._last = snapshot
        self._present(snapshot)

    def refresh(self) -> None:
        """Redraw the last snapshot right away if the window has changed size."""
        if self._last is not None and self._window_size() != self._last_size:
            self._present(self._last)

    def _present(self, snapshot: Snapshot) -> None:
        self._last_size = self._window_size()
        cv2.imshow(self.title, render(snapshot, *self._last_size))

    def toggle_fullscreen(self) -> None:
        if not self._created:
            return
        self._fullscreen = not self._fullscreen
        mode = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN, mode)