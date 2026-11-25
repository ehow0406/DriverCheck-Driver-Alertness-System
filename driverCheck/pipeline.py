"""The monitoring pipeline, run on a worker thread.

Capture, face and eye detection, the fatigue logic, alerts, sound, and logging
all run here. They keep going even when the window system takes the main
thread away from the display, for example while the user drags or resizes the
window on Windows. The main thread only draws frames and reads keys.

Everything the worker uses is passed in, so it can be tested with fakes.
"""

from __future__ import annotations

import threading

from driverCheck.display import Snapshot


def clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


class SharedFrame:
    """Hands the newest snapshot from the worker to the display."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame = None
        self._fresh = False

    def put(self, frame) -> None:
        with self._cond:
            self._frame = frame
            self._fresh = True
            self._cond.notify()

    def take(self, timeout: float):
        """Return the newest frame if there is one, else None after `timeout`."""
        with self._cond:
            if not self._fresh:
                self._cond.wait(timeout)
            if not self._fresh:
                return None
            self._fresh = False
            return self._frame


class MonitorWorker(threading.Thread):
    def __init__(self, *, source, detector, classifier, tracker, machine, alarm,
                 logger=None, display: bool = True, duration_s: float | None = None) -> None:
        super().__init__(name="monitor-worker", daemon=True)
        self.source = source
        self.detector = detector
        self.classifier = classifier
        self.tracker = tracker
        self.machine = machine
        self.alarm = alarm
        self.logger = logger
        self.display = display
        self.duration_s = duration_s

        self.shared = SharedFrame()
        self.stop_event = threading.Event()     # set by the main thread to stop the worker
        self.finished = threading.Event()       # set by the worker when it has ended
        self.reset_event = threading.Event()    # requests from the keyboard
        self.mute_event = threading.Event()
        self.error: BaseException | None = None
        self.frames = 0
        self._t = 0.0

    def run(self) -> None:
        try:
            while not self.stop_event.is_set():
                self._handle_requests()
                frame = self.source.read()
                if frame is None:
                    break
                self._t = frame.timestamp_ms / 1000.0
                if self.duration_s is not None and self._t >= self.duration_s:
                    break
                self._process(frame)
        except BaseException as err:   # handed to the main thread to report
            self.error = err
        finally:
            self.finished.set()

    def _handle_requests(self) -> None:
        if self.reset_event.is_set():
            self.reset_event.clear()
            self.tracker.reset()
            self.machine.reset()
            self.alarm.stop()
            print(f"[{clock(self._t)}] Reset.")
        if self.mute_event.is_set():
            self.mute_event.clear()
            print("Sound muted." if self.alarm.toggle_mute() else "Sound on.")

    def _process(self, frame) -> None:
        self.frames += 1
        t = self._t

        result = self.detector.detect(frame.image, frame.timestamp_ms)
        probs: list = []
        p_open = None
        if result is not None:
            crops = [result.left_eye.crop(frame.image), result.right_eye.crop(frame.image)]
            probs = self.classifier.predict_open(crops)
            valid = [p for p in probs if p is not None]
            if valid:
                p_open = sum(valid) / len(valid)

        self.tracker.update(t, p_open)
        change = self.machine.update(t, self.tracker.perclos, self.tracker.closed_s,
                                     self.tracker.face_lost_s)
        if change is not None:
            print(f"[{clock(change.time_s)}] {change.new.name:<8} {change.reason}")
            self.alarm.on_change(change)
            if change.clear_history:
                self.tracker.clear_window()
        if self.logger:
            self.logger.log(t, self.machine.state.name, self.tracker.perclos,
                            self.tracker.closed_s, self.tracker.longest_closure_s,
                            self.tracker.p_open, p_open is not None)

        if self.display:
            self._publish(frame.image, result, probs)

    def _publish(self, image, result, probs) -> None:
        """Hand the display the raw frame and the numbers; it does the drawing at
        the window's own resolution, so text stays sharp at any window size."""
        face_box, eyes = None, []
        if result is not None:
            face_box = result.face_box
            regions = (result.left_eye, result.right_eye)
            leftmost = min(range(2), key=lambda i: regions[i].box[0])   # leftmost on screen
            eyes = [(region.box, p, "right" if i == leftmost else "left")
                    for i, (region, p) in enumerate(zip(regions, probs))]
        self.shared.put(Snapshot(
            image=image, face_box=face_box, eyes=tuple(eyes),
            state=self.machine.state.name, perclos=self.tracker.perclos,
            closed_s=self.tracker.closed_s, t_s=self._t, reason=self.machine.reason))