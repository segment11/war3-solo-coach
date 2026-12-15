from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class NormalizedROI(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0, lt=1.0)
    y: float = Field(ge=0.0, lt=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> NormalizedROI:
        if self.x + self.w > 1.0001:
            raise ValueError(f"ROI horizontal span exceeds 1.0: x={self.x}, w={self.w}")
        if self.y + self.h > 1.0001:
            raise ValueError(f"ROI vertical span exceeds 1.0: y={self.y}, h={self.h}")
        return self

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        if width <= 0 or height <= 0:
            raise ValueError(f"Frame dimensions must be positive, got width={width}, height={height}")
        x1 = max(0, min(width - 1, int(round(self.x * width))))
        y1 = max(0, min(height - 1, int(round(self.y * height))))
        x2 = max(x1 + 1, min(width, int(round((self.x + self.w) * width))))
        y2 = max(y1 + 1, min(height, int(round((self.y + self.h) * height))))
        return x1, y1, x2, y2


class HUDProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    rois: dict[str, NormalizedROI] = Field(min_length=1)

    def crop(self, frame_bgr: np.ndarray, roi_name: str) -> np.ndarray:
        if roi_name not in self.rois:
            raise KeyError(f"ROI {roi_name!r} not defined in HUD profile {self.name!r}")
        if frame_bgr.ndim < 2:
            raise ValueError(f"Expected frame with at least 2 dimensions, got shape {frame_bgr.shape}")
        height, width = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.rois[roi_name].to_pixels(width, height)
        return frame_bgr[y1:y2, x1:x2]

    def draw_debug_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        if frame_bgr.ndim < 2:
            raise ValueError(f"Expected frame with at least 2 dimensions, got shape {frame_bgr.shape}")
        out = frame_bgr.copy()
        height, width = out.shape[:2]
        for name, roi in self.rois.items():
            x1, y1, x2, y2 = roi.to_pixels(width, height)
            cv2.rectangle(out, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 255, 0), 2)
            label_y = y1 - 4 if y1 >= 18 else min(height - 4, y1 + 14)
            cv2.putText(
                out,
                name,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return out


class MapCampDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camp_id: str = Field(min_length=1)
    tier: Literal["green", "orange", "red"]
    quadrant: Literal["own_main", "natural", "center", "enemy_half"]
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    radius: float = Field(default=0.045, gt=0.0, le=0.25)


class MapCreepProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    map_name: str = Field(min_length=1)
    camps: list[MapCampDef] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_camp_ids(self) -> MapCreepProfile:
        seen: set[str] = set()
        for camp in self.camps:
            if camp.camp_id in seen:
                raise ValueError(f"Duplicate camp_id {camp.camp_id!r} in map profile {self.map_name!r}")
            seen.add(camp.camp_id)
        return self


@runtime_checkable
class FrameSource(Protocol):
    def grab(self) -> np.ndarray | None: ...
    def close(self) -> None: ...


def _load_yaml_mapping(path: str | Path, label: str) -> dict[str, Any]:
    file_path = Path(path)
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{label} YAML must be a non-empty mapping: {file_path}")
    return raw


def load_hud_profile(path: str | Path) -> HUDProfile:
    raw = _load_yaml_mapping(path, "HUD profile")
    return HUDProfile.model_validate(raw)


def load_map_profile(path: str | Path) -> MapCreepProfile:
    raw = _load_yaml_mapping(path, "Map profile")
    return MapCreepProfile.model_validate(raw)
