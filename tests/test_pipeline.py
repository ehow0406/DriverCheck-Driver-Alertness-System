import threading
import time
from types import SimpleNamespace

import numpy as np

from driverCheck.alerts import AlertState, AlertStateMachine, Thresholds
from driverCheck.frames import Frame
from driverCheck.metrics import FatigueTracker
from driverCheck.pipeline import MonitorWorker, SharedFrame

FPS = 30


class FakeSource:
    def __init__(self, n=None):
        self.n, self.i = n, 0

    def read(self):
        if self.n is not None and self.i >= self.n:
            return None
        frame = Frame(np.zeros((48, 64, 3), np.uint8), int(self.i * 1000 / FPS))
        self.i += 1
        return frame


class FakeEye:
    def __init__(self, box):
        self.box = box

    def crop(self, image):
        x1, y1, x2, y2 = self.box
        return image[y1:y2, x1:x2]


class FakeDetector:
    def detect(self, image, timestamp_ms):
        return SimpleNamespace(face_box=(5, 5, 50, 40),
                               left_eye=FakeEye((10, 10, 20, 20)),
                               right_eye=FakeEye((30, 10, 40, 20)))


class FakeClassifier:
    """Eyes are closed for frames [closed_from, closed_to)."""

    def __init__(self, closed_from, closed_to):
        self.calls, self.closed_from, self.closed_to = 0, closed_from, closed_to

    def predict_open(self, crops):
        closed = self.closed_from <= self.calls < self.closed_to
        self.calls += 1
        return [0.02 if closed else 0.95] * len(crops)


class FakeAlarm:
    available = True

    def __init__(self):
        self.changes, self.stopped, self.muted = [], 0, False

    def on_change(self, change):
        self.changes.append(change)

    def stop(self):
        self.stopped += 1

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted


class FakeLogger:
    def __init__(self):
        self.rows = []

    def log(self, *row):
        self.rows.append(row)


def make_worker(source, classifier=None, display=False, logger=None, alarm=None):
    return MonitorWorker(
        source=source, detector=FakeDetector(),
        classifier=classifier or FakeClassifier(0, 0),
        tracker=FatigueTracker(),
        machine=AlertStateMachine(Thresholds(critical_recover_s=1.0)),
        alarm=alarm or FakeAlarm(), logger=logger, display=display)


def test_a_microsleep_drives_the_alarm_and_the_log():
    alarm, logger = FakeAlarm(), FakeLogger()
    worker = make_worker(FakeSource(8 * FPS), FakeClassifier(3 * FPS, 6 * FPS),
                         logger=logger, alarm=alarm)
    worker.run()                                    # run in this thread, deterministically
    assert worker.error is None and worker.finished.is_set()
    assert worker.frames == 8 * FPS
    assert [c.new for c in alarm.changes] == [
        AlertState.WARNING, AlertState.CRITICAL, AlertState.ALERT]
    assert len(logger.rows) == 8 * FPS


def test_snapshots_are_published_for_the_display():
    worker = make_worker(FakeSource(3), display=True)
    worker.run()
    snap = worker.shared.take(timeout=0)
    assert snap is not None and snap.image.shape == (48, 64, 3)
    assert snap.face_box == (5, 5, 50, 40) and len(snap.eyes) == 2
    assert snap.state == "ALERT"
    assert sorted(align for _, _, align in snap.eyes) == ["left", "right"]


def test_reset_and_mute_requests_are_handled_by_the_worker():
    alarm = FakeAlarm()
    worker = make_worker(FakeSource(2), alarm=alarm)
    worker.reset_event.set()
    worker.mute_event.set()
    worker.run()
    assert alarm.stopped == 1 and alarm.muted is True
    assert not worker.reset_event.is_set() and not worker.mute_event.is_set()


def test_a_failing_source_is_reported_not_swallowed():
    class BrokenSource:
        def read(self):
            raise RuntimeError("camera unplugged")

    worker = make_worker(BrokenSource())
    worker.run()
    assert isinstance(worker.error, RuntimeError) and worker.finished.is_set()


def test_worker_thread_runs_independently_and_stops_on_request():
    worker = make_worker(FakeSource())              # endless source
    worker.start()
    deadline = time.time() + 3
    while worker.frames < 5 and time.time() < deadline:
        time.sleep(0.01)
    assert worker.frames >= 5                       # it is processing on its own
    worker.stop_event.set()
    worker.join(timeout=3)
    assert not worker.is_alive() and worker.finished.is_set()


def test_shared_frame_returns_the_newest_frame_once():
    shared = SharedFrame()
    assert shared.take(timeout=0) is None
    shared.put("old")
    shared.put("new")
    assert shared.take(timeout=0) == "new"
    assert shared.take(timeout=0) is None


def test_shared_frame_wakes_a_waiting_reader():
    shared = SharedFrame()
    result = []
    reader = threading.Thread(target=lambda: result.append(shared.take(timeout=2)))
    reader.start()
    time.sleep(0.05)
    shared.put("frame")
    reader.join(timeout=3)
    assert result == ["frame"]