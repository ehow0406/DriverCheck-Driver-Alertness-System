"""The live monitoring loop: camera -> face -> eye state -> fatigue -> alerts."""

from __future__ import annotations

import sys

import cv2

from driverCheck.alerts import AlertStateMachine, StateChange
from driverCheck.audio import AlarmPlayer
from driverCheck.classifier import EyeClassifier
from driverCheck.display import draw_eye, draw_face_box, draw_hud, draw_no_face
from driverCheck.face import FaceDetector
from driverCheck.frames import FrameSource
from driverCheck.metrics import FatigueTracker
from driverCheck.session import SessionLogger


def _clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def _announce(change: StateChange) -> None:
    print(f"[{_clock(change.time_s)}] {change.new.name:<8} {change.reason}")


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

    keys = "Keys: 'r' resets, " + ("'m' mutes, " if alarm.available else "") + "'q' quits."
    print("Monitoring started. " + (keys if display else "Press Ctrl+C to stop."))
    if logger:
        print(f"Logging to {logger.path}")

    frames = 0
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            t = frame.timestamp_ms / 1000.0
            if duration_s is not None and t >= duration_s:
                break
            frames += 1

            result = detector.detect(frame.image, frame.timestamp_ms)
            probs: list = []
            p_open = None
            if result is not None:
                crops = [result.left_eye.crop(frame.image), result.right_eye.crop(frame.image)]
                probs = classifier.predict_open(crops)
                valid = [p for p in probs if p is not None]
                if valid:
                    p_open = sum(valid) / len(valid)

            tracker.update(t, p_open)
            change = machine.update(t, tracker.perclos, tracker.closed_s, tracker.face_lost_s)
            if change is not None:
                _announce(change)
                alarm.on_change(change)
                if change.clear_history:
                    tracker.clear_window()
            if logger:
                logger.log(t, machine.state.name, tracker.perclos, tracker.closed_s,
                           tracker.longest_closure_s, tracker.p_open, p_open is not None)

            if display:
                image = frame.image
                if result is not None:
                    draw_face_box(image, result.face_box)
                    for region, p in zip((result.left_eye, result.right_eye), probs):
                        draw_eye(image, region.box, p)
                else:
                    draw_no_face(image)
                draw_hud(image, machine.state.name, tracker.perclos, tracker.closed_s, t,
                         machine.reason)
                cv2.imshow("DriverCheck - monitor", image)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    tracker.reset()
                    machine.reset()
                    alarm.stop()
                    print(f"[{_clock(t)}] Reset.")
                if key == ord("m") and alarm.available:
                    print("Sound muted." if alarm.toggle_mute() else "Sound on.")
    except KeyboardInterrupt:
        print("\nStopped.")
    except cv2.error as err:
        print(f"Display error: {err}\nTry --no-display.", file=sys.stderr)
        return 1
    finally:
        alarm.stop()
        source.release()
        detector.close()
        cv2.destroyAllWindows()
        if logger:
            logger.close()

    print(f"\nProcessed {frames} frames.")
    if logger:
        print(f"Session saved to {logger.path}")
        print("View the summary with: python main.py report")
    return 0