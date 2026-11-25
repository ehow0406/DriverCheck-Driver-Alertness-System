"""The live monitoring command: sets everything up, then runs the pipeline on a
worker thread while the main thread shows the window and reads the keyboard."""

from __future__ import annotations

import sys

import cv2

from driverCheck.alerts import AlertStateMachine
from driverCheck.audio import AlarmPlayer
from driverCheck.classifier import EyeClassifier
from driverCheck.display import DisplayWindow
from driverCheck.face import FaceDetector
from driverCheck.frames import FrameSource
from driverCheck.metrics import FatigueTracker
from driverCheck.pipeline import MonitorWorker
from driverCheck.session import SessionLogger


def run_monitor(*, camera: int | None = None, video: str | None = None,
                model: str | None = None, window_s: float = 30.0,
                duration_s: float | None = None, display: bool = True,
                log: bool = True, sound: bool = True) -> int:
    """Run until the video ends, `duration_s` passes, or the user presses 'q'.

    Raises CameraError / ModelError if a camera or model can't be set up.
    """
    classifier = EyeClassifier(model)
    detector = FaceDetector()
    try:
        source = FrameSource(camera=camera, video=video)
    except BaseException:
        detector.close()
        raise

    tracker = FatigueTracker(window_s=window_s)
    machine = AlertStateMachine()
    logger = SessionLogger() if log else None
    alarm = AlarmPlayer(enabled=sound)
    if sound and not alarm.available:
        print(f"Sound alerts unavailable ({alarm.reason}); using visual alerts only.")

    keys = ("Keys: 'r' resets, " + ("'m' mutes, " if alarm.available else "")
            + "'f' fullscreen, 'q' quits. The window can be resized.")
    print("Monitoring started. " + (keys if display else "Press Ctrl+C to stop."))
    if logger:
        print(f"Logging to {logger.path}")

    worker = MonitorWorker(source=source, detector=detector, classifier=classifier,
                           tracker=tracker, machine=machine, alarm=alarm,
                           logger=logger, display=display, duration_s=duration_s)
    window = DisplayWindow("DriverCheck - monitor")
    exit_code = 0
    worker.start()
    try:
        while not worker.finished.is_set():
            if not display:
                worker.finished.wait(0.2)
                continue
            snapshot = worker.shared.take(timeout=0.05)
            if snapshot is not None:
                window.show_snapshot(snapshot)
            else:
                window.refresh()      # redraw at once if the window was resized
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                window.toggle_fullscreen()
            if key == ord("r"):
                worker.reset_event.set()
            if key == ord("m") and alarm.available:
                worker.mute_event.set()
    except KeyboardInterrupt:
        print("\nStopped.")
    except cv2.error as err:
        print(f"Display error: {err}\nTry --no-display.", file=sys.stderr)
        exit_code = 1
    finally:
        worker.stop_event.set()
        worker.join(timeout=5)
        alarm.stop()
        source.release()
        detector.close()
        cv2.destroyAllWindows()
        if logger:
            logger.close()

    if worker.error is not None:
        raise worker.error

    print(f"\nProcessed {worker.frames} frames.")
    if logger:
        print(f"Session saved to {logger.path}")
        print("View the summary with: python main.py report")
    return exit_code
