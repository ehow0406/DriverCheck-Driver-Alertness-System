"""Command-line interface for DriverCheck."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from driverCheck.camera import CameraError, list_cameras, open_camera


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drivercheck", description="Driver alertness monitoring system."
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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)