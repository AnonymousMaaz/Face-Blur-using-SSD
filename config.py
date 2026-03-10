"""
config.py
─────────
Loads config.yaml, validates every field with Pydantic v2,
and exposes a single `load_config()` helper used by the rest
of the application.

Design notes
  • Each logical section is a separate Pydantic model → SRP
  • Validators enforce safe ranges / coerce bad values so the
    system never crashes due to a typo in the YAML file.
  • All fields have sensible failsafe defaults so the app runs
    even with a minimal or missing YAML file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal, Union

import cv2
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# DNN backend / target maps
# ──────────────────────────────────────────────────────────────────────────────

_BACKEND_MAP: dict[str, int] = {
    "default": cv2.dnn.DNN_BACKEND_DEFAULT,
    "cuda": cv2.dnn.DNN_BACKEND_CUDA,
    "opencl": cv2.dnn.DNN_BACKEND_OPENCV,  # OpenCV's OpenCL backend
    "halide": cv2.dnn.DNN_BACKEND_HALIDE,
    "vulkan": cv2.dnn.DNN_BACKEND_VKCOM,
}

_TARGET_MAP: dict[str, int] = {
    "cpu": cv2.dnn.DNN_TARGET_CPU,
    "cuda": cv2.dnn.DNN_TARGET_CUDA,
    "opencl": cv2.dnn.DNN_TARGET_OPENCL,
    "myriad": cv2.dnn.DNN_TARGET_MYRIAD,
    "hddl": cv2.dnn.DNN_TARGET_HDDL,
}


# ──────────────────────────────────────────────────────────────────────────────
# Section models
# ──────────────────────────────────────────────────────────────────────────────


class ModelConfig(BaseModel):
    prototxt_path: str = Field(default="weights/deploy.prototxt.txt")
    model_path: str = Field(default="weights/res10_300x300_ssd_iter_140000.caffemodel")
    input_size: int = Field(default=300, ge=32, le=1024)
    mean: list[float] = Field(default=[104.0, 117.0, 123.0])
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    backend: Literal["default", "cuda", "opencl", "halide", "vulkan"] = "default"
    target: Literal["cpu", "cuda", "opencl", "myriad", "hddl"] = "cpu"

    @field_validator("mean")
    @classmethod
    def validate_mean(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            logger.warning(
                "mean must have exactly 3 values; resetting to [104.0, 117.0, 123.0]"
            )
            return [104.0, 117.0, 123.0]
        return v

    @field_validator("prototxt_path", "model_path")
    @classmethod
    def warn_if_missing(cls, v: str) -> str:
        if not Path(v).exists():
            logger.warning(
                "File not found at startup: '%s' — ensure it exists before running.", v
            )
        return v

    @property
    def cv2_backend(self) -> int:
        return _BACKEND_MAP.get(self.backend, cv2.dnn.DNN_BACKEND_DEFAULT)

    @property
    def cv2_target(self) -> int:
        return _TARGET_MAP.get(self.target, cv2.dnn.DNN_TARGET_CPU)

    @property
    def mean_tuple(self) -> tuple[float, float, float]:
        return tuple(self.mean)  # type: ignore[return-value]


class CameraConfig(BaseModel):
    index: Union[int, str] = Field(default=0)  # int for webcam, str for RTSP / file
    width: int = Field(default=640, ge=160, le=7680)
    height: int = Field(default=480, ge=120, le=4320)
    fps: int = Field(default=30, ge=1, le=240)


class BlurConfig(BaseModel):
    method: Literal["gaussian", "pixelate", "median"] = "gaussian"

    # Minimum kernel — auto-scaled up based on face size at runtime
    kernel_size: int = Field(default=51, ge=3, le=301)

    # How many blur passes to apply — more passes = more destruction
    blur_passes: int = Field(default=3, ge=1, le=10)

    # Extra pixels added to ALL four sides of every detected bounding box before
    # blurring. Compensates for faces that extend slightly beyond the detected
    # region. Automatically clamped to frame bounds — never causes index errors.
    bbox_padding: int = Field(default=20, ge=0, le=300)

    # Pixelate only: number of pixel blocks (lower = bigger squares = less detail)
    pixelate_blocks: int = Field(default=6, ge=2, le=50)

    show_confidence: bool = True
    show_bbox: bool = False

    @field_validator("kernel_size")
    @classmethod
    def must_be_odd(cls, v: int) -> int:
        """OpenCV GaussianBlur / medianBlur require an odd kernel size."""
        if v % 2 == 0:
            v += 1
            logger.warning("kernel_size must be odd; auto-corrected to %d", v)
        return v


class DisplayConfig(BaseModel):
    window_name: str = Field(default="Face Blur — Real Time", min_length=1)
    show_fps: bool = True
    quit_key: str = Field(default="q", min_length=1, max_length=1)


class PerformanceConfig(BaseModel):
    frame_queue_size: int = Field(default=2, ge=1, le=30)
    detection_resize_width: int = Field(default=0, ge=0, le=3840)
    skip_frames: int = Field(default=0, ge=0, le=60)


# ──────────────────────────────────────────────────────────────────────────────
# Root config
# ──────────────────────────────────────────────────────────────────────────────


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    blur: BlurConfig = Field(default_factory=BlurConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)

    @model_validator(mode="after")
    def warn_cuda_without_support(self) -> "AppConfig":
        if self.model.target == "cuda":
            build_info = cv2.getBuildInformation()
            if "CUDA" not in build_info or "YES" not in build_info:
                logger.warning(
                    "target='cuda' requested but OpenCV was not built with CUDA support. "
                    "Falling back to CPU."
                )
                # Pydantic models are immutable by default; use object.__setattr__
                object.__setattr__(self.model, "target", "cpu")
        return self


# ──────────────────────────────────────────────────────────────────────────────
# Public loader
# ──────────────────────────────────────────────────────────────────────────────


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """
    Load and validate configuration from a YAML file.

    Falls back to all defaults if the file is absent or malformed,
    so the application can always start.

    Args:
        path: Path to the YAML config file.

    Returns:
        Validated AppConfig instance.
    """
    config_path = Path(path)

    if not config_path.exists():
        logger.warning(
            "Config file '%s' not found. Using all default values.", config_path
        )
        return AppConfig()

    try:
        with config_path.open("r", encoding="utf-8") as f:
            raw: dict = yaml.safe_load(f) or {}

        config = AppConfig(**raw)
        logger.info("Configuration loaded successfully from '%s'.", config_path)
        return config

    except yaml.YAMLError as exc:
        logger.error("YAML parse error in '%s': %s — using defaults.", config_path, exc)
        return AppConfig()

    except Exception as exc:  # Pydantic ValidationError or unexpected
        logger.error(
            "Config validation error: %s — using defaults where possible.", exc
        )
        # Try to load whatever sub-sections are valid
        try:
            raw_again: dict = (
                yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            )
            # Build each section independently so one bad section doesn't kill all
            safe: dict = {}
            for section, model_cls in [
                ("model", ModelConfig),
                ("camera", CameraConfig),
                ("blur", BlurConfig),
                ("display", DisplayConfig),
                ("performance", PerformanceConfig),
            ]:
                try:
                    safe[section] = model_cls(**(raw_again.get(section) or {}))
                except Exception:
                    safe[section] = model_cls()
            return AppConfig(**safe)
        except Exception:
            return AppConfig()
