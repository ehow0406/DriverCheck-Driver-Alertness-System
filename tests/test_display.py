import cv2
import numpy as np
import pytest

from driverCheck.display import DisplayWindow, Snapshot, draw_eye, fit_to_window, render

def frame(w=640, h=480):
    return np.full((h, w, 3), 200, np.uint8)

@pytest.mark.parametrize("win_w,win_h", [(640, 480), (1920, 1080), (800, 1200), (300, 200), (1280, 480)])
def test_output_always_matches_the_window_size(win_w, win_h):
    assert fit_to_window(frame(), win_w, win_h).shape == (win_h, win_w, 3)

def test_picture_keeps_its_proportions_with_black_bars():
    out = fit_to_window(frame(), 1920, 1080)          # 4:3 picture in a 16:9 window
    content = np.where(out.max(axis=2) > 0)
    width = content[1].max() - content[1].min() + 1
    height = content[0].max() - content[0].min() + 1
    assert height == 1080 and abs(width / height - 4 / 3) < 0.01
    assert out[540, 0].max() == 0                      # left bar is black
    assert out[540, 960].max() == 200                  # picture fills the middle

def test_window_not_ready_returns_the_image_unchanged():
    img = frame()
    assert fit_to_window(img, 0, 0) is img

def test_right_aligned_label_ends_at_the_boxes_right_edge():
    left, right = frame(), frame()
    draw_eye(left, (200, 200, 260, 250), 0.97, align="left")
    draw_eye(right, (200, 200, 260, 250), 0.97, align="right")
    columns = lambda img: np.where((img != 200).any(axis=2).any(axis=0))[0]
    assert columns(left).min() >= 196      # a left-aligned label starts at the box's left edge
    assert columns(left).max() > 262       # ...and runs out past the box's right edge
    assert columns(right).max() <= 262     # a right-aligned label ends at the box's right edge
    assert columns(right).min() < 196      # ...and runs out past the box's left edge

def snapshot(**overrides):
    fields = dict(image=frame(), face_box=(100, 100, 200, 200),
                  eyes=(((110, 120, 140, 140), 0.97, "right"), ((160, 120, 190, 140), 0.99, "left")),
                  state="WARNING", perclos=0.25, closed_s=1.2, t_s=3.0, reason="eyes closed for 1.0s")
    fields.update(overrides)
    return Snapshot(**fields)

def test_render_fills_the_window_and_never_alters_the_stored_frame():
    snap = snapshot()
    before = snap.image.copy()
    assert render(snap, 1280, 720).shape == (720, 1280, 3)
    assert render(snap).shape == (480, 640, 3)         # no window size yet: native size
    assert (snap.image == before).all()

def test_overlays_are_drawn_at_the_windows_resolution():
    small, big = render(snapshot(), 640, 480), render(snapshot(), 1920, 1080)
    # The HUD panel is a dark block at the picture's top-left corner; it should
    # be proportionally bigger in a bigger window, not a small block that was stretched.
    panel_rows = lambda img, x: int((img[:, x].max(axis=1) < 150).sum())
    assert panel_rows(big, 245) > 2 * panel_rows(small, 5)

def test_boxes_move_with_the_picture():
    big = render(snapshot(), 1920, 1080)               # picture is 1440x1080, starting at x=240
    face = (255, 200, 0)
    columns = [x for x in range(455, 475) if (big[300, x] == face).all()]
    assert columns                                      # left edge of the face box at 240 + 100 * 2.25

def test_window_is_created_free_ratio_and_without_the_qt_toolbar(monkeypatch):
    seen = {}
    monkeypatch.setattr(cv2, "namedWindow", lambda title, flags: seen.update(flags=flags))
    DisplayWindow("test")._create()
    assert seen["flags"] & cv2.WINDOW_FREERATIO     # reports the real window size
    assert seen["flags"] & cv2.WINDOW_GUI_NORMAL    # no toolbar or status line