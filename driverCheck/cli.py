"""Command-line interface for DriverCheck."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from driverCheck.camera import CameraError, list_cameras, open_camera
from driverCheck.models import ModelError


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

        print("Showing live preview. Press 'q' in the window to quit.")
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
            cv2.imshow("DriverCheck - camera preview", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return 0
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
    try:
        if not args.no_display:
            print("Showing face/eye detection. Press 'q' in the window to quit.")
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
            cv2.imshow("DriverCheck - face detection", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)