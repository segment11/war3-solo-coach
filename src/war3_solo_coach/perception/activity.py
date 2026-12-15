from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel

from war3_solo_coach.perception.minimap import MinimapAnalysis
from war3_solo_coach.state.models import ActivityState

_DOWNSCALE_SIZE = (320, 180)  # (width, height)
_RED_MIN_RATIO = 0.002
_FRIENDLY_BATTLE_MIN_RATIO = 0.002
_FRIENDLY_CREEP_MIN_RATIO = 0.0015
_CREEP_MIN_RATIO = 0.002
_BATTLE_MIN_MOTION = 0.04
_EARLY_THREAT_MAX_SECONDS = 180.0


class ActivityObservation(BaseModel):
    activity: ActivityState
    viewport_enemy_spotted: bool
    should_auto_scout: bool
    motion_score: float


class ActivityClassifier:
    """Classifies real-time player activity from the 3D viewport and minimap state."""

    def __init__(self, auto_scout_cooldown_seconds: float = 15.0) -> None:
        if auto_scout_cooldown_seconds < 0.0:
            raise ValueError("auto_scout_cooldown_seconds must be non-negative")
        self.auto_scout_cooldown_seconds = auto_scout_cooldown_seconds
        self._prev_gray: np.ndarray | None = None
        self._last_auto_scout_ts: float | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._last_auto_scout_ts = None

    def classify(
        self,
        viewport_bgr: np.ndarray,
        minimap: MinimapAnalysis,
        elapsed_seconds: float = 0.0,
        now: float | None = None,
    ) -> ActivityObservation:
        timestamp = elapsed_seconds if now is None else now
        if self._last_auto_scout_ts is not None and timestamp < self._last_auto_scout_ts:
            self._last_auto_scout_ts = None

        if viewport_bgr.size == 0 or viewport_bgr.ndim < 3 or viewport_bgr.shape[2] < 3:
            red_ratio = 0.0
            friendly_ratio = 0.0
            creep_ratio = 0.0
            motion_score = 0.0
        else:
            bgr = viewport_bgr[:, :, :3] if viewport_bgr.shape[2] > 3 else viewport_bgr
            if bgr.shape[1] != _DOWNSCALE_SIZE[0] or bgr.shape[0] != _DOWNSCALE_SIZE[1]:
                small = cv2.resize(bgr, _DOWNSCALE_SIZE, interpolation=cv2.INTER_AREA)
            else:
                small = bgr

            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

            red_ratio = float(np.mean(((h <= 8) | (h >= 172)) & (s >= 165) & (v >= 150)))
            friendly_ratio = float(
                np.mean((((h >= 40) & (h <= 85)) | ((h >= 100) & (h <= 130))) & (s >= 140) & (v >= 140))
            )
            creep_ratio = float(np.mean((h >= 14) & (h <= 32) & (s >= 160) & (v >= 160)))

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                motion_score = float(np.mean(cv2.absdiff(gray, self._prev_gray)) / 255.0)
            else:
                motion_score = 0.0
            self._prev_gray = gray

        viewport_enemy_spotted = red_ratio >= _RED_MIN_RATIO

        if (
            viewport_enemy_spotted
            and friendly_ratio >= _FRIENDLY_BATTLE_MIN_RATIO
            and motion_score >= _BATTLE_MIN_MOTION
        ):
            activity = ActivityState.IN_BATTLE
        elif viewport_enemy_spotted or minimap.camera_quadrant == "enemy_half":
            activity = ActivityState.SCOUTING
        elif creep_ratio >= _CREEP_MIN_RATIO and friendly_ratio >= _FRIENDLY_CREEP_MIN_RATIO:
            activity = ActivityState.MF_CREEPING
        elif minimap.camera_quadrant in ("own_main", "natural"):
            activity = ActivityState.BASE_MACRO
        else:
            activity = ActivityState.UNKNOWN

        early_enemy_minimap_threat = elapsed_seconds < _EARLY_THREAT_MAX_SECONDS and any(
            event.kind == "enemy_blip" and event.quadrant in ("own_main", "natural")
            for event in minimap.events
        )

        trigger_scout = (
            viewport_enemy_spotted
            or minimap.camera_quadrant == "enemy_half"
            or early_enemy_minimap_threat
        )
        should_auto_scout = False
        if trigger_scout and (
            self._last_auto_scout_ts is None
            or (timestamp - self._last_auto_scout_ts) >= self.auto_scout_cooldown_seconds
        ):
            should_auto_scout = True
            self._last_auto_scout_ts = timestamp

        return ActivityObservation(
            activity=activity,
            viewport_enemy_spotted=viewport_enemy_spotted,
            should_auto_scout=should_auto_scout,
            motion_score=motion_score,
        )
