"""
main.py
───────
Entry point for the real-time face blur pipeline.

Architecture
────────────
  ┌──────────────┐   frames    ┌────────────────┐   detections   ┌─────────────┐
  │ FrameGrabber │ ──────────► │  FaceDetector  │ ─────────────► │ FaceBlurrer │
  │  (Thread)    │             │  (main thread) │                │ (main thread│
  └──────────────┘             └────────────────┘                └─────────────┘
                                                                        │
                                                                   cv2.imshow

The camera capture runs in a *daemon thread* so the main thread
is never blocked waiting for I/O.  Detection + blur run in the
main thread (OpenCV DNN is not thread-safe for concurrent calls
on the same Net object).

Performance levers (all in config.yaml)
  • frame_queue_size       – drop stale frames, keep latency low
  • detection_resize_width – shrink frame before inference
  • skip_frames            – run detection every N frames
  • backend / target       – CUDA / OpenCL for GPU acceleration
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2

from blur import FaceBlurrer
from camera import FrameGrabber
from config import AppConfig, load_config
from face_detector import Detection, FaceDetector

# ──────────────────────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# FPS overlay helper
# ──────────────────────────────────────────────────────────────────────────────


class FPSCounter:
    """Rolling-average FPS counter."""

    def __init__(self, window: int = 30) -> None:
        self._times: list[float] = []
        self._window = window

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

    def draw(self, frame, fps: float) -> None:
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────


def run(config: AppConfig) -> None:
    """
    Start the real-time face-blur pipeline.

    Exits cleanly on:
      • pressing the configured quit key
      • camera failure
      • KeyboardInterrupt  (Ctrl-C)
    """
    detector = FaceDetector(config.model)
    if not detector.is_ready:
        logger.critical("Detector failed to initialise — aborting.")
        sys.exit(1)

    blurrer = FaceBlurrer(config.blur)
    grabber = FrameGrabber(config.camera, config.performance)
    fps_ctr = FPSCounter()

    perf = config.performance
    disp = config.display
    quit_key = ord(disp.quit_key)
    resize_w = perf.detection_resize_width
    skip_frames = perf.skip_frames

    # Last known detections — re-used on skipped frames so blur is always shown
    last_detections: list[Detection] = []
    frame_count = 0

    if not grabber.start():
        logger.critical("Camera failed to open — aborting.")
        sys.exit(1)

    logger.info("Pipeline running — press '%s' to quit.", disp.quit_key)

    try:
        while grabber.is_running:
            frame = grabber.read()
            if frame is None:
                # No new frame yet; yield CPU and retry
                time.sleep(0.001)
                continue

            frame_count += 1

            # ── optional downscale before detection ───────────────────────
            if resize_w > 0 and frame.shape[1] > resize_w:
                scale_ratio = resize_w / frame.shape[1]
                detect_frame = cv2.resize(
                    frame,
                    (resize_w, int(frame.shape[0] * scale_ratio)),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                detect_frame = frame

            # ── detection (potentially skipped) ───────────────────────────
            if skip_frames == 0 or (frame_count % (skip_frames + 1) == 0):
                last_detections = detector.detect(detect_frame)

                # If we detected on a resized frame, scale boxes back up
                if resize_w > 0 and detect_frame is not frame:
                    sx = frame.shape[1] / detect_frame.shape[1]
                    sy = frame.shape[0] / detect_frame.shape[0]
                    last_detections = _scale_detections(last_detections, sx, sy)

            # ── blur ──────────────────────────────────────────────────────
            output = blurrer.apply(frame, last_detections)

            # ── FPS overlay ───────────────────────────────────────────────
            fps = fps_ctr.tick()
            if disp.show_fps:
                fps_ctr.draw(output, fps)

            # ── display ───────────────────────────────────────────────────
            cv2.imshow(disp.window_name, output)

            key = cv2.waitKey(1) & 0xFF
            if key == quit_key or key == 27:  # 27 = Escape
                logger.info("Quit key pressed — exiting.")
                break

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received — shutting down.")

    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error in main loop: %s", exc)

    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        logger.info("Pipeline shut down cleanly.")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _scale_detections(
    detections: list[Detection], sx: float, sy: float
) -> list[Detection]:
    """Re-scale bounding boxes after frame resize."""
    from face_detector import Detection as D

    return [
        D(
            confidence=d.confidence,
            x1=int(d.x1 * sx),
            y1=int(d.y1 * sy),
            x2=int(d.x2 * sx),
            y2=int(d.y2 * sy),
        )
        for d in detections
    ]


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time face blur using OpenCV DNN."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        metavar="PATH",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--camera",
        default=None,
        metavar="INDEX",
        help="Override camera index/path from config",
    )
    parser.add_argument(
        "--blur",
        choices=["gaussian", "pixelate", "median"],
        default=None,
        help="Override blur method from config",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        metavar="0-1",
        help="Override confidence threshold from config",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config = load_config(args.config)

    # CLI overrides — handy for quick experiments without editing the YAML
    if args.camera is not None:
        cam_index = int(args.camera) if args.camera.isdigit() else args.camera
        object.__setattr__(config.camera, "index", cam_index)

    if args.blur is not None:
        object.__setattr__(config.blur, "method", args.blur)

    if args.confidence is not None:
        object.__setattr__(
            config.model, "confidence_threshold", max(0.0, min(1.0, args.confidence))
        )

    run(config)
