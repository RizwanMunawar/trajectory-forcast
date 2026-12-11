from dataclasses import dataclass
from typing import List, Optional, Tuple

import math

import yaml


@dataclass
class ForecastConfig:
    """Tunable settings for detection, tracking, forecasting and drawing.

    Visual sizes left as ``None`` are filled in from the video resolution, so
    output looks consistent on any input while any value can still be overridden.
    """

    # Detection and tracking.
    conf: float = 0.4
    tracker: str = "bytetrack.yaml"
    classes: Optional[List[int]] = None
    imgsz: Optional[int] = None
    half: bool = False
    device: Optional[str] = None

    # Trajectory and forecasting.
    history: int = 30
    min_points: int = 5
    forecast_steps: int = 35
    min_speed: float = 1.0
    process_noise: float = 1.0
    measurement_noise: float = 10.0
    max_gap_frames: int = 5
    confidence_floor: float = 0.1
    confidence_exponent: float = 1.0

    # Drawing (auto-scaled from resolution when left as None).
    forecast_color: Tuple[int, int, int] = (108, 27, 255)
    line_thickness: Optional[int] = None
    forecast_thickness: Optional[int] = None
    forecast_radius: Optional[int] = None
    font_scale: Optional[float] = None
    font_thickness: Optional[int] = None
    padding: Optional[int] = None

    forecast_seconds: Optional[float] = None

    def resolve_forecast_steps(self, fps: float) -> int:
        """Resolve a time horizon while preserving the legacy frame-based default."""
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        return self.forecast_steps if self.forecast_seconds is None else max(1, round(fps * self.forecast_seconds))

    def __post_init__(self):
        """Validate settings and apply the default class list."""
        if not math.isfinite(self.conf) or not 0 <= self.conf <= 1:
            raise ValueError("conf must be between 0 and 1")
        if self.imgsz is not None and (isinstance(self.imgsz, bool) or not isinstance(self.imgsz, int) or self.imgsz <= 0):
            raise ValueError("imgsz must be a positive integer")
        if self.forecast_seconds is not None and (not math.isfinite(self.forecast_seconds) or self.forecast_seconds <= 0):
            raise ValueError("forecast_seconds must be finite and positive")
        if self.forecast_steps < 1 or self.min_points < 2 or self.history < self.min_points:
            raise ValueError("Require forecast_steps >= 1 and history >= min_points >= 2")
        if self.max_gap_frames < 0:
            raise ValueError("max_gap_frames must be non-negative")
        if not math.isfinite(self.process_noise) or self.process_noise < 0:
            raise ValueError("process_noise must be finite and non-negative")
        if not math.isfinite(self.measurement_noise) or self.measurement_noise <= 0:
            raise ValueError("measurement_noise must be finite and positive")
        if not math.isfinite(self.min_speed) or self.min_speed < 0:
            raise ValueError("min_speed must be finite and non-negative")
        if self.classes is None:
            self.classes = [0, 2, 5, 6, 7]
        if not 0.0 < self.confidence_floor <= 1.0:
            raise ValueError("confidence_floor must be in (0, 1]")
        if not math.isfinite(self.confidence_exponent) or self.confidence_exponent < 0.0:
            raise ValueError("confidence_exponent must be finite and non-negative")

    @classmethod
    def from_yaml(cls, path: str) -> "ForecastConfig":
        """Build a config from a YAML file.

        Args:
            path (str): Path to the YAML config file.

        Returns:
            ForecastConfig: The loaded configuration.
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("Configuration YAML must contain a mapping of settings")
        return cls(**data)

    def resolve_visuals(self, width: int, height: int) -> None:
        """Fill any unset drawing sizes based on the video resolution.

        Sizes scale with the frame diagonal relative to 1080p, so lines and text
        stay readable on both small and 4K videos. Values set by the user are
        left unchanged.

        Args:
            width (int): Frame width in pixels.
            height (int): Frame height in pixels.
        """
        diagonal = (width ** 2 + height ** 2) ** 0.5
        reference = (1920 ** 2 + 1080 ** 2) ** 0.5
        scale = min(max(diagonal / reference, 0.5), 3.0)

        if self.line_thickness is None:
            self.line_thickness = max(1, round(2 * scale))
        if self.forecast_thickness is None:
            self.forecast_thickness = max(1, round(2 * scale))
        if self.forecast_radius is None:
            self.forecast_radius = max(2, round(6 * scale))
        if self.font_scale is None:
            self.font_scale = round(1.2 * scale, 2)
        if self.font_thickness is None:
            self.font_thickness = max(1, round(3 * scale))
        if self.padding is None:
            self.padding = max(2, round(8 * scale))
