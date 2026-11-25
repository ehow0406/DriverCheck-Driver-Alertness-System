"""Command-line interface for DriverCheck."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from driverCheck.camera import CameraError, list_cameras, open_camera
from driverCheck.display import DisplayWindow, draw_eye
from driverCheck.models import EYE_MODEL_NAME, ModelError, models_dir


def cmd_cameras(args: argparse.Namespace) -> int:
    print("Scanning for cameras...")
    cameras = list_cameras(args.max_index)
    if not cameras:
        print("No working cameras found.")
        return 1
    for cam in cameras:
        print(f"  [{cam.index}] {cam.width}x{cam.height}")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    try:
        cap = open_camera(args.camera)
    except CameraError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    try:
        if args.no_display:
            ok, frame = cap.read()
            if not ok:
                print("Error: could not read a frame.", file=sys.stderr)
                return 1
            h, w = frame.shape[:2]
            print(f"Camera OK: captured one {w}x{h} frame.")
            return 0

        print("Showing live preview. Keys: 'f' fullscreen, 'q' quits. "
              "The window can be resized.")
        window = DisplayWindow("DriverCheck - camera preview")
        last = time.perf_counter()
        fps = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: lost the camera feed.", file=sys.stderr)
                return 1

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            cv2.putText(frame, f"{fps:.0f} FPS", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            window.show(frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return 0
            if key == ord("f"):
                window.toggle_fullscreen()
    except cv2.error as err:
        print(f"Display error: {err}\nTry --no-display.", file=sys.stderr)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def cmd_detect(args: argparse.Namespace) -> int:
    # Imported here so `cameras` and `preview` work without loading MediaPipe.
    from driverCheck.face import FaceDetector
    from driverCheck.frames import FrameSource

    try:
        source = FrameSource(camera=args.camera, video=args.video)
        detector = FaceDetector()
    except (CameraError, ModelError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    seen = total = 0
    window = DisplayWindow("DriverCheck - face detection")
    try:
        if not args.no_display:
            print("Showing face/eye detection. Keys: 'f' fullscreen, 'q' quits.")
        while True:
            frame = source.read()
            if frame is None:
                break
            total += 1
            result = detector.detect(frame.image, frame.timestamp_ms)
            if result is not None:
                seen += 1

            if args.no_display:
                if total >= args.max_frames:
                    break
                continue

            image = frame.image
            if result is not None:
                for box, color in ((result.face_box, (255, 200, 0)),
                                   (result.left_eye.box, (0, 255, 0)),
                                   (result.right_eye.box, (0, 255, 0))):
                    cv2.rectangle(image, box[:2], box[2:], color, 2)
            else:
                cv2.putText(image, "No face", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            window.show(image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                window.toggle_fullscreen()
    except cv2.error as err:
        print(f"Display error: {err}\nTry --no-display.", file=sys.stderr)
        return 1
    finally:
        source.release()
        detector.close()
        cv2.destroyAllWindows()

    if total:
        print(f"Face found in {seen} of {total} frames ({100 * seen / total:.0f}%).")
    return 0 if total else 1


def cmd_train(args: argparse.Namespace) -> int:
    # Imported here so other commands start fast and don't need PyTorch.
    from driverCheck.dataset import DatasetError
    from driverCheck.train import train_eye_model

    output = Path(args.output) if args.output else models_dir() / EYE_MODEL_NAME
    try:
        train_eye_model(
            data_dir=Path(args.data_dir), output=output, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            max_images=args.max_images,
        )
    except DatasetError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


def _save_eye_crops(image, result) -> int:
    """Save both eye crops as the model sees them (grayscale, resized)."""
    from driverCheck.model import prepare_gray

    folder = models_dir().parent / "captures"
    folder.mkdir(exist_ok=True)
    stamp = int(time.time() * 1000)
    saved = 0
    for side, region in (("left", result.left_eye), ("right", result.right_eye)):
        crop = region.crop(image)
        if crop.size == 0:
            continue
        gray = prepare_gray(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        ok, buffer = cv2.imencode(".png", gray)
        if ok:
            buffer.tofile(str(folder / f"{stamp}_{side}.png"))
            saved += 1
    return saved


def cmd_eyes(args: argparse.Namespace) -> int:
    # Imported here so other commands start fast and don't need PyTorch/MediaPipe.
    from driverCheck.classifier import EyeClassifier
    from driverCheck.face import FaceDetector
    from driverCheck.frames import FrameSource

    try:
        classifier = EyeClassifier(args.model)
        detector = FaceDetector()
        source = FrameSource(camera=args.camera, video=args.video)
    except (CameraError, ModelError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    metrics = classifier.checkpoint.get("metrics", {})
    if "test_balanced_accuracy" in metrics:
        print(f"Model loaded (balanced accuracy on unseen MRL subjects: "
              f"{metrics['test_balanced_accuracy']:.1%}).")
    if not args.no_display:
        print("Showing live eye state. Keys: 's' saves the eye crops, "
              "'f' fullscreen, 'q' quits.")

    frames = with_eyes = closed_frames = 0
    open_sum = 0.0
    fps, last = 0.0, time.perf_counter()
    window = DisplayWindow("DriverCheck - eye state")
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            frames += 1
            result = detector.detect(frame.image, frame.timestamp_ms)
            probs: list = []
            if result is not None:
                crops = [result.left_eye.crop(frame.image),
                         result.right_eye.crop(frame.image)]
                probs = classifier.predict_open(crops)
                valid = [p for p in probs if p is not None]
                if valid:
                    mean_open = sum(valid) / len(valid)
                    with_eyes += 1
                    open_sum += mean_open
                    closed_frames += mean_open < 0.5

            if args.no_display:
                if frames >= args.max_frames:
                    break
                continue

            image = frame.image
            if result is not None:
                cv2.rectangle(image, result.face_box[:2], result.face_box[2:],
                              (255, 200, 0), 2)
                for region, p in zip((result.left_eye, result.right_eye), probs):
                    draw_eye(image, region.box, p)
            else:
                cv2.putText(image, "No face", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            cv2.putText(image, f"{fps:.0f} FPS", (10, image.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            window.show(image)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                window.toggle_fullscreen()
            if key == ord("s") and result is not None:
                print(f"Saved {_save_eye_crops(frame.image, result)} crop(s) to captures/")
    except cv2.error as err:
        print(f"Display error: {err}\nTry --no-display.", file=sys.stderr)
        return 1
    finally:
        source.release()
        detector.close()
        cv2.destroyAllWindows()

    print(f"\nFrames processed: {frames}; eyes found in {with_eyes}.")
    if with_eyes:
        print(f"Eyes read as closed in {closed_frames} frames "
              f"({closed_frames / with_eyes:.1%} of frames with eyes found).")
        print(f"Average open confidence: {open_sum / with_eyes:.1%}")
    return 0 if frames else 1


def cmd_monitor(args: argparse.Namespace) -> int:
    # Imported here so other commands start fast and don't need PyTorch/MediaPipe.
    from driverCheck.monitor import run_monitor

    try:
        return run_monitor(
            camera=args.camera, video=args.video, model=args.model,
            window_s=args.window, duration_s=args.duration,
            display=not args.no_display, log=not args.no_log,
            sound=not args.mute,
        )
    except (CameraError, ModelError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


def cmd_report(args: argparse.Namespace) -> int:
    from driverCheck.report import SessionError, build_report

    try:
        print(build_report(args.session))
    except SessionError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driverCheck", description="Driver alertness monitoring system."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cams = sub.add_parser("cameras", help="list working cameras")
    p_cams.add_argument("--max-index", type=int, default=10,
                        help="highest camera index to probe (default: 10)")
    p_cams.set_defaults(func=cmd_cameras)

    p_prev = sub.add_parser("preview", help="test a camera with a live preview")
    p_prev.add_argument("--camera", type=int, default=None,
                        help="camera index (default: first working camera)")
    p_prev.add_argument("--no-display", action="store_true",
                        help="grab a single frame and print its size")
    p_prev.set_defaults(func=cmd_preview)

    p_det = sub.add_parser("detect", help="show face and eye detection")
    source = p_det.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=None,
                        help="camera index (default: first working camera)")
    source.add_argument("--video", type=str, default=None,
                        help="use a video file instead of a camera")
    p_det.add_argument("--no-display", action="store_true",
                       help="no window; process frames and print a summary")
    p_det.add_argument("--max-frames", type=int, default=100,
                       help="frames to process with --no-display (default: 100)")
    p_det.set_defaults(func=cmd_detect)

    p_train = sub.add_parser("train", help="train the eye-state model")
    p_train.add_argument("--data-dir", required=True,
                         help="folder containing the MRL Eye images")
    p_train.add_argument("--output", default=None,
                         help="where to save the model (default: models/eye_state.pt)")
    p_train.add_argument("--epochs", type=int, default=8)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--max-images", type=int, default=None,
                         help="cap training images, for a quick test run")
    p_train.set_defaults(func=cmd_train)

    p_eyes = sub.add_parser("eyes", help="show live open/closed eye detection")
    source = p_eyes.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=None,
                        help="camera index (default: first working camera)")
    source.add_argument("--video", type=str, default=None,
                        help="use a video file instead of a camera")
    p_eyes.add_argument("--model", type=str, default=None,
                        help="path to a trained model (default: models/eye_state.pt)")
    p_eyes.add_argument("--no-display", action="store_true",
                        help="no window; process frames and print a summary")
    p_eyes.add_argument("--max-frames", type=int, default=100,
                        help="frames to process with --no-display (default: 100)")
    p_eyes.set_defaults(func=cmd_eyes)

    p_mon = sub.add_parser("monitor", help="monitor driver alertness live")
    source = p_mon.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=None,
                        help="camera index (default: first working camera)")
    source.add_argument("--video", type=str, default=None,
                        help="use a video file instead of a camera")
    p_mon.add_argument("--model", type=str, default=None,
                       help="path to a trained model (default: models/eye_state.pt)")
    p_mon.add_argument("--window", type=float, default=30.0,
                       help="PERCLOS window in seconds (default: 30)")
    p_mon.add_argument("--duration", type=float, default=None,
                       help="stop after this many seconds of footage")
    p_mon.add_argument("--no-display", action="store_true",
                       help="no window; print alerts in the terminal only")
    p_mon.add_argument("--no-log", action="store_true",
                       help="don't write a session file")
    p_mon.add_argument("--mute", action="store_true",
                       help="no sound alerts (visual alerts only)")
    p_mon.set_defaults(func=cmd_monitor)

    p_rep = sub.add_parser("report", help="summarise a monitoring session")
    p_rep.add_argument("--session", type=str, default=None,
                       help="session CSV to report on (default: the most recent)")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)