"""
blur.py
───────
Responsible solely for applying a blur effect to detected face
regions on a frame.  No detection logic lives here.

SOLID alignment
  S – Single responsibility: blur only
  O – New blur methods can be added without touching existing code
  L – Any subclass of FaceBlurrer must honour the apply() contract
  I – Callers only depend on apply(); internals are hidden
  D – Depends on BlurConfig abstraction injected at construction
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from config import BlurConfig
from face_detector import Detection

logger = logging.getLogger(__name__)


class FaceBlurrer:
    """
    Applies a configurable blur effect to each detected face region.

    Example::

        cfg     = load_config().blur
        blurrer = FaceBlurrer(cfg)
        output  = blurrer.apply(frame, detections)
    """

    def __init__(self, config: BlurConfig) -> None:
        self._config = config

    # ── public ────────────────────────────────────────────────────────────────

    def apply(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """
        Return a copy of *frame* with every detected face blurred.

        Never raises — on any per-face error the face is skipped and
        processing continues, so the output is always a valid frame.
        """
        if frame is None or frame.size == 0:
            logger.warning("apply() received an empty frame — returning as-is.")
            return frame

        output = frame.copy()

        for det in detections:
            try:
                self._blur_face(output, det)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to blur detection %s: %s", det, exc)

        return output

    # ── private ───────────────────────────────────────────────────────────────

    def _blur_face(self, frame: np.ndarray, det: Detection) -> None:
        """
        In-place blur of one face region.

        Masking strategy
        ────────────────
        A face is roughly oval, not square.  We:
          1. Expand the bbox by `bbox_padding` on every side.
          2. Blur the entire expanded ROI.
          3. Build a soft-edged elliptical mask the same size as the ROI.
          4. Composite:  output = blurred * mask + original * (1 - mask)

        The result is that only the elliptical face area is blurred;
        the rectangular corners of the bbox are left completely untouched.
        """
        x1, y1, x2, y2 = det.box
        h, w = frame.shape[:2]

        # ── 1. Expand bbox with padding, clamp to frame ───────────────────
        pad = self._config.bbox_padding
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        if x2 <= x1 or y2 <= y1:
            return

        roi_h = y2 - y1
        roi_w = x2 - x1

        # ── 2. Blur the full rectangular ROI ─────────────────────────────
        roi = frame[y1:y2, x1:x2]
        blurred_roi = self._apply_blur_method(roi)

        # ── 3. Build elliptical mask ──────────────────────────────────────
        mask = self._make_ellipse_mask(roi_h, roi_w)

        # ── 4. Composite blurred + original using the mask ────────────────
        # mask  shape: (roi_h, roi_w, 1)   float32 in [0, 1]
        # Pixels inside ellipse  → blurred_roi
        # Pixels outside ellipse → original roi (sharp background untouched)
        composited = (
            blurred_roi.astype(np.float32) * mask
            + roi.astype(np.float32) * (1.0 - mask)
        ).astype(np.uint8)

        frame[y1:y2, x1:x2] = composited

        # ── 5. Optional overlays ──────────────────────────────────────────
        if self._config.show_bbox:
            # Draw the ellipse outline instead of a rectangle
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = (roi_w // 2, roi_h // 2)
            cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 255, 0), 1)

        if self._config.show_confidence:
            label = f"{det.confidence:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 4, 12)),
                cv2.FONT_HERSHEY_COMPLEX,
                0.4,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )

    # ── mask builder ──────────────────────────────────────────────────────────

    def _make_ellipse_mask(self, roi_h: int, roi_w: int) -> np.ndarray:
        """
        Return a float32 mask (roi_h, roi_w, 1) with values in [0, 1].

        The ellipse fills the ROI and is feathered (Gaussian-blurred) at
        its edges so the blend is smooth — no hard visible boundary.

        Feathering radius scales with ROI size so it always looks natural
        regardless of how close or far the face is from the camera.
        """
        mask = np.zeros((roi_h, roi_w), dtype=np.uint8)

        center = (roi_w // 2, roi_h // 2)
        axes = (roi_w // 2, roi_h // 2)
        cv2.ellipse(
            mask,
            center,
            axes,
            angle=0,
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
        )  # filled

        # Feather the hard ellipse edge with a Gaussian blur on the mask itself.
        # Kernel = ~10 % of the shorter side, minimum 21, always odd.
        feather_k = max(21, int(min(roi_h, roi_w) * 0.10))
        if feather_k % 2 == 0:
            feather_k += 1
        mask = cv2.GaussianBlur(mask, (feather_k, feather_k), 0)

        # Normalise to [0, 1] and add channel dim for broadcasting
        return (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]

    def _apply_blur_method(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0:
            return roi

        method = self._config.method

        if method == "gaussian":
            return self._gaussian_obliterate(roi)
        elif method == "median":
            return self._median_obliterate(roi)
        elif method == "pixelate":
            return self._pixelate(roi)
        else:
            logger.warning(
                "Unknown blur method '%s'; falling back to gaussian.", method
            )
            return self._gaussian_obliterate(roi)

    # ── blur internals ────────────────────────────────────────────────────────

    def _adaptive_kernel(self, roi: np.ndarray) -> int:
        """
        Compute a kernel size that scales with the face ROI so that even a
        large face is completely obliterated.

        Strategy: use ~60 % of the smaller ROI dimension, clamped to a
        minimum of the config kernel_size, always forced odd.
        """
        h, w = roi.shape[:2]
        # 60 % of the shorter side guarantees full coverage regardless of face size
        adaptive = int(min(h, w) * 0.6)
        # Never go below the user's configured minimum
        k = max(adaptive, self._config.kernel_size)
        # OpenCV requires odd kernel
        if k % 2 == 0:
            k += 1
        return k

    def _gaussian_obliterate(self, roi: np.ndarray) -> np.ndarray:
        """
        Multi-pass Gaussian blur with an adaptive kernel.
        Three passes compound the effect so even sharp edges vanish.
        """
        k = self._adaptive_kernel(roi)
        result = roi
        for _ in range(self._config.blur_passes):
            result = cv2.GaussianBlur(result, (k, k), 0)
        return result

    def _median_obliterate(self, roi: np.ndarray) -> np.ndarray:
        """
        Multi-pass median blur with adaptive kernel.
        Median is slower than Gaussian but handles edges differently.
        """
        k = self._adaptive_kernel(roi)
        # medianBlur is slow for large kernels; cap at 51 and compensate with passes
        k = min(k, 51)
        result = roi
        for _ in range(self._config.blur_passes):
            result = cv2.medianBlur(result, k)
        return result

    def _pixelate(self, roi: np.ndarray) -> np.ndarray:
        """
        Shrink to a tiny grid then enlarge — zero detail survives.
        Uses config.pixelate_blocks (default 6) for an 8-bit mosaic look.
        """
        h, w = roi.shape[:2]
        blocks = self._config.pixelate_blocks
        bh = max(1, h // blocks)
        bw = max(1, w // blocks)
        small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_LINEAR)
        mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return mosaic
