"""On-screen drawing helpers shared by the live commands.

All text is drawn on a semi-transparent dark panel so it stays readable on
any background, including bright walls and windows.
"""

from __future__ import annotations

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
STATE_COLORS = {          # BGR
    "ALERT": (0, 200, 0),
    "WARNING": (0, 165, 255),
    "CRITICAL": (50, 50, 255),
}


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


def draw_eye(image, box, p_open) -> None:
    """Draw an eye box, green if open and red if closed, with the confidence."""
    x1, y1, x2, y2 = box
    if p_open is None:
        color, text = (160, 160, 160), "?"
    elif p_open >= 0.5:
        color, text = (0, 255, 0), f"open {p_open:.0%}"
    else:
        color, text = (60, 60, 255), f"closed {1 - p_open:.0%}"
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    _label(image, text, (x1, max(y1 - 8, 16)), 0.5, color, 1, pad=3)


def draw_face_box(image, box) -> None:
    cv2.rectangle(image, box[:2], box[2:], (255, 200, 0), 2)


def draw_no_face(image) -> None:
    _label(image, "No face found", (10, image.shape[0] - 14), 0.7, (60, 60, 255), 2, pad=6)


def draw_hud(image, state: str, perclos: float | None, closed_s: float, t_s: float,
             reason: str = "") -> None:
    """Alert state, PERCLOS, closure time, and why; flashes a banner when critical."""
    color = STATE_COLORS[state]
    shown = "warming up..." if perclos is None else f"{perclos:.0%}"
    lines = [
        (state, (10, 34), 1.0, color, 2),
        (f"PERCLOS: {shown}", (10, 62), 0.6, WHITE, 1),
        (f"Eyes closed: {closed_s:.1f}s", (10, 86), 0.6, WHITE, 1),
    ]
    if reason and state != "ALERT":
        lines.append((f"Why: {reason}", (10, 110), 0.55, WHITE, 1))
    width = max(cv2.getTextSize(text, FONT, scale, th)[0][0]
                for text, _, scale, _, th in lines)
    _panel(image, 0, 0, width + 24, 98 + (24 if len(lines) > 3 else 0))  # one panel behind the text
    for text, origin, scale, text_color, thickness in lines:
        cv2.putText(image, text, origin, FONT, scale, text_color, thickness, cv2.LINE_AA)

    if state == "CRITICAL" and int(t_s * 2) % 2 == 0:
        h, w = image.shape[:2]
        cv2.rectangle(image, (0, 0), (w - 1, h - 1), color, 12)
        _label(image, "WAKE UP!", (w // 2 - 110, h - 30), 1.4, WHITE, 3,
               pad=12, fill=(0, 0, 220), alpha=0.85)