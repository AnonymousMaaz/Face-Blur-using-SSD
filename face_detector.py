"""
face_detector.py
────────────────
Responsible solely for loading the DNN model and returning
structured detection results.  No drawing, no blurring.

SOLID alignment
  S – Single responsibility: detection only
  O – Open for extension (swap model via constructor injection)
  L – Returns a plain list[Detection] consumed by any caller
  I – Thin interface; callers only need detect()
  D – Depends on ModelConfig abstraction, not concrete file paths
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import ModelConfig

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Data transfer object
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Detection:
    """Immutable value object representing one detected face."""

    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def is_valid(self) -> bool:
        """Reject zero-area or inverted boxes."""
        return self.width > 0 and self.height > 0


# ──────────────────────────────────────────────────────────────────────────────
# FaceDetector
# ──────────────────────────────────────────────────────────────────────────────


class FaceDetector:
    """
    Wraps an OpenCV DNN network and exposes a single ``detect()`` method.

    Example::

        cfg      = load_config().model
        detector = FaceDetector(cfg)
        dets     = detector.detect(frame)   # list[Detection]
    """

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self._network: cv2.dnn.Net | None = None
        self._load_network()

    # ── public ────────────────────────────────────────────────────────────────

    def detect(self, image: np.ndarray) -> list[Detection]:
        """
        Run face detection on a single BGR frame.

        Returns an empty list on any error so the pipeline never crashes.
        """
        if self._network is None:
            logger.error("Network not loaded — skipping detection.")
            return []

        if image is None or image.size == 0:
            logger.warning("detect() received an empty frame — skipping.")
            return []

        try:
            return self._run_inference(image)
        except cv2.error as exc:
            logger.error("OpenCV error during detection: %s", exc)
            return []
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected detection error: %s", exc)
            return []

    @property
    def is_ready(self) -> bool:
        return self._network is not None

    # ── private ───────────────────────────────────────────────────────────────

    def _load_network(self) -> None:
        prototxt = Path(self._config.prototxt_path)
        weights = Path(self._config.model_path)

        try:
            if not prototxt.exists():
                raise FileNotFoundError(f"Prototxt not found: {prototxt}")
            if not weights.exists():
                raise FileNotFoundError(f"Model weights not found: {weights}")

            net = cv2.dnn.readNetFromCaffe(str(prototxt), str(weights))
            net.setPreferableBackend(self._config.cv2_backend)
            net.setPreferableTarget(self._config.cv2_target)

            self._network = net
            logger.info(
                "Model loaded  backend=%-8s  target=%s",
                self._config.backend,
                self._config.target,
            )

        except FileNotFoundError as exc:
            logger.critical("Cannot load model: %s", exc)
            self._network = None
        except cv2.error as exc:
            logger.critical("OpenCV failed to read model: %s", exc)
            self._network = None
        except Exception as exc:  # noqa: BLE001
            logger.critical("Unexpected model-load error: %s", exc)
            self._network = None

    def _run_inference(self, image: np.ndarray) -> list[Detection]:
        cfg = self._config
        h, w = image.shape[:2]
        size = cfg.input_size

        # 1 – pre-process: resize → blob
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR),
            scalefactor=1.0,
            size=(size, size),
            mean=cfg.mean_tuple,
            swapRB=False,
            crop=False,
        )

        # 2 – forward pass
        self._network.setInput(blob)
        raw = self._network.forward()  # shape: (1, 1, N, 7)

        # 3 – decode + filter
        results: list[Detection] = []
        scale = np.array([w, h, w, h], dtype=np.float32)

        for i in range(raw.shape[2]):
            confidence = float(raw[0, 0, i, 2])
            if confidence < cfg.confidence_threshold:
                continue

            coords = (raw[0, 0, i, 3:7] * scale).astype(int)
            x1 = int(np.clip(coords[0], 0, w))
            y1 = int(np.clip(coords[1], 0, h))
            x2 = int(np.clip(coords[2], 0, w))
            y2 = int(np.clip(coords[3], 0, h))

            det = Detection(confidence=confidence, x1=x1, y1=y1, x2=x2, y2=y2)
            if det.is_valid():
                results.append(det)

        return results
