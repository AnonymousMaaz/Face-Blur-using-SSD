"""
camera.py
─────────
Isolates camera I/O from the main processing loop.

A background *daemon* thread continuously reads frames from
OpenCV's VideoCapture and puts them into a bounded queue.
The main thread always pulls the latest frame without blocking
on I/O, which removes the biggest bottleneck in a real-time
pipeline (camera drivers can take 15–30 ms per read).

SOLID alignment
  S – Responsible only for frame capture
  O – CameraConfig drives behaviour; no hard-coded values
  D – Depends on CameraConfig, not concrete camera indices
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import cv2
import numpy as np

from config import CameraConfig, PerformanceConfig

logger = logging.getLogger(__name__)


class FrameGrabber:
    """
    Threaded frame grabber.  Runs a background daemon thread that
    continuously captures frames and stores the most recent one in
    a ``queue.Queue``.

    Usage::

        grabber = FrameGrabber(camera_cfg, perf_cfg)
        grabber.start()

        while grabber.is_running:
            frame = grabber.read()    # None if nothing yet
            if frame is not None:
                process(frame)

        grabber.stop()
    """

    def __init__(self, camera_cfg: CameraConfig, perf_cfg: PerformanceConfig) -> None:
        self._cam_cfg = camera_cfg
        self._perf_cfg = perf_cfg
        self._cap: cv2.VideoCapture | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=perf_cfg.frame_queue_size
        )
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    # ── public ────────────────────────────────────────────────────────────────

    def start(self) -> bool:
        """
        Open the camera and start the background capture thread.

        Returns:
            True if the camera opened successfully, False otherwise.
        """
        try:
            index = self._cam_cfg.index
            # Convert numeric string → int for webcam indices
            if isinstance(index, str) and index.isdigit():
                index = int(index)

            self._cap = cv2.VideoCapture(index)
            if not self._cap.isOpened():
                logger.critical("Cannot open camera at index/path: %s", index)
                return False

            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cam_cfg.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cam_cfg.height)
            self._cap.set(cv2.CAP_PROP_FPS, self._cam_cfg.fps)

            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
            logger.info(
                "Camera opened: %s  resolution=%dx%d  fps=%.1f",
                index,
                actual_w,
                actual_h,
                actual_fps,
            )

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._capture_loop,
                name="FrameGrabber",
                daemon=True,
            )
            self._thread.start()
            return True

        except Exception as exc:  # noqa: BLE001
            logger.critical("Failed to start FrameGrabber: %s", exc)
            return False

    def read(self) -> np.ndarray | None:
        """
        Return the most recent frame, or ``None`` if none is available yet.
        Non-blocking — never stalls the caller.
        """
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Signal the capture thread to exit and release the camera."""
        logger.info("Stopping FrameGrabber…")
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=3.0)

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error releasing camera: %s", exc)
            finally:
                self._cap = None

        logger.info("FrameGrabber stopped.")

    @property
    def is_running(self) -> bool:
        return (
            not self._stop_event.is_set()
            and self._thread is not None
            and self._thread.is_alive()
        )

    # ── private ───────────────────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """Background thread: read frames as fast as the camera allows."""
        consecutive_failures = 0
        max_failures = 10

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                logger.error("Camera became unavailable in capture loop.")
                break

            ret, frame = self._cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                logger.warning(
                    "Failed to read frame (%d/%d).",
                    consecutive_failures,
                    max_failures,
                )
                if consecutive_failures >= max_failures:
                    logger.critical(
                        "Too many consecutive read failures — stopping capture."
                    )
                    self._stop_event.set()
                    break
                time.sleep(0.05)
                continue

            consecutive_failures = 0

            # Drop stale frames if the consumer is slower than the camera
            # (keeps queue at most 1 frame behind)
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()  # discard oldest
                except queue.Empty:
                    pass
                self._queue.put_nowait(frame)
