from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from war3_solo_coach.capture.base import HUDProfile
from war3_solo_coach.perception.digits import DigitTemplateReader
from war3_solo_coach.state.models import GameState, HeroState, UpkeepLevel

_UPKEEP_MIN_RATIO = 0.02
_IDLE_WORKER_MIN_RATIO = 0.12
_HERO_ACTIVE_MIN_FILL = 0.03
_BAR_COL_MIN_VERTICAL_RATIO = 0.25
_CLOCK_PHASE_MIN_RATIO = 0.08
_CLOCK_PHASE_DOMINANCE_RATIO = 1.8

DayNightPhase = Literal["day", "night", "unknown"]


class HUDParseResult(BaseModel):
    state: GameState
    confidences: dict[str, float] = Field(default_factory=dict)
    day_night_phase: DayNightPhase = "unknown"


class HUDParser:
    """Extracts structured GameState HUD fields from a raw BGR game frame."""

    def __init__(
        self,
        profile: HUDProfile,
        digit_reader: DigitTemplateReader | None = None,
        min_confidence: float = 0.55,
    ) -> None:
        self.profile = profile
        self.digit_reader = digit_reader or DigitTemplateReader.from_opencv_font()
        self.min_confidence = min_confidence

    @staticmethod
    def _parse_upkeep(crop_bgr: np.ndarray) -> tuple[UpkeepLevel, float]:
        if crop_bgr.size == 0 or crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
            return UpkeepLevel.UNKNOWN, 0.0
        bgr = crop_bgr[:, :, :3] if crop_bgr.shape[2] > 3 else crop_bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        vivid = (s >= 80) & (v >= 80)

        green_ratio = float(np.mean(vivid & (h >= 35) & (h <= 85)))
        yellow_ratio = float(np.mean(vivid & (h >= 15) & (h < 35)))
        red_ratio = float(np.mean(vivid & ((h < 15) | (h > 168))))

        candidates = (
            (green_ratio, UpkeepLevel.NONE),
            (yellow_ratio, UpkeepLevel.LOW),
            (red_ratio, UpkeepLevel.HIGH),
        )
        best_ratio, best_level = max(candidates, key=lambda item: item[0])
        if best_ratio < _UPKEEP_MIN_RATIO:
            return UpkeepLevel.UNKNOWN, 0.0
        return best_level, min(1.0, best_ratio)

    @staticmethod
    def _measure_bar_fill(crop_bgr: np.ndarray, *, is_mana: bool) -> float:
        if crop_bgr.size == 0 or crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
            return 0.0
        bgr = crop_bgr[:, :, :3] if crop_bgr.shape[2] > 3 else crop_bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        vivid = (s >= 80) & (v >= 80)
        if is_mana:
            mask = vivid & (h >= 95) & (h <= 135)
        else:
            # Green / yellow / red health bar hues
            mask = vivid & ((h <= 85) | (h >= 168))

        col_filled = np.mean(mask, axis=0) >= _BAR_COL_MIN_VERTICAL_RATIO
        width = mask.shape[1]
        if width <= 0:
            return 0.0
        return float(np.count_nonzero(col_filled)) / float(width)

    @staticmethod
    def _detect_idle_worker(crop_bgr: np.ndarray) -> tuple[bool, float]:
        if crop_bgr.size == 0 or crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
            return False, 0.0
        bgr = crop_bgr[:, :, :3] if crop_bgr.shape[2] > 3 else crop_bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        active_ratio = float(np.mean((hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 100)))
        return active_ratio > _IDLE_WORKER_MIN_RATIO, active_ratio

    @staticmethod
    def _parse_day_night_clock(crop_bgr: np.ndarray) -> DayNightPhase:
        if crop_bgr.size == 0 or crop_bgr.ndim < 3 or crop_bgr.shape[2] < 3:
            return "unknown"
        bgr = crop_bgr[:, :, :3] if crop_bgr.shape[2] > 3 else crop_bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        sun_ratio = float(np.mean((h >= 12) & (h <= 40) & (s >= 90) & (v >= 130)))
        moon_ratio = float(np.mean((h >= 95) & (h <= 135) & (s >= 70) & (v >= 100)))
        if sun_ratio >= _CLOCK_PHASE_MIN_RATIO and sun_ratio >= _CLOCK_PHASE_DOMINANCE_RATIO * moon_ratio:
            return "day"
        if moon_ratio >= _CLOCK_PHASE_MIN_RATIO and moon_ratio >= _CLOCK_PHASE_DOMINANCE_RATIO * sun_ratio:
            return "night"
        return "unknown"

    def parse(self, frame_bgr: np.ndarray) -> HUDParseResult:
        if frame_bgr.size == 0 or frame_bgr.ndim < 3 or frame_bgr.shape[2] < 3:
            return HUDParseResult(state=GameState(in_game=False), confidences={})

        bgr = frame_bgr[:, :, :3] if frame_bgr.shape[2] > 3 else frame_bgr
        confidences: dict[str, float] = {}

        gold, gold_conf = self.digit_reader.read_int(
            self.profile.crop(bgr, "gold"),
            min_confidence=self.min_confidence,
        )
        confidences["gold"] = gold_conf

        lumber, lumber_conf = self.digit_reader.read_int(
            self.profile.crop(bgr, "lumber"),
            min_confidence=self.min_confidence,
        )
        confidences["lumber"] = lumber_conf

        food_pair, food_conf = self.digit_reader.read_fraction(
            self.profile.crop(bgr, "food"),
            min_confidence=self.min_confidence,
        )
        food_used, food_max = food_pair if food_pair is not None else (None, None)
        confidences["food"] = food_conf

        upkeep, upkeep_conf = self._parse_upkeep(self.profile.crop(bgr, "upkeep"))
        confidences["upkeep"] = upkeep_conf

        heroes: list[HeroState] = []
        for slot in (1, 2, 3):
            hp_key = f"hero_{slot}_hp"
            mp_key = f"hero_{slot}_mp"
            if hp_key not in self.profile.rois or mp_key not in self.profile.rois:
                continue
            hp_fill = self._measure_bar_fill(self.profile.crop(bgr, hp_key), is_mana=False)
            mp_fill = self._measure_bar_fill(self.profile.crop(bgr, mp_key), is_mana=True)
            if hp_fill >= _HERO_ACTIVE_MIN_FILL or mp_fill >= _HERO_ACTIVE_MIN_FILL:
                heroes.append(
                    HeroState(
                        slot=slot,
                        hp_pct=min(1.0, max(0.0, hp_fill)),
                        mana_pct=min(1.0, max(0.0, mp_fill)),
                        alive=hp_fill >= _HERO_ACTIVE_MIN_FILL,
                    )
                )

        idle_worker, idle_ratio = self._detect_idle_worker(self.profile.crop(bgr, "idle_worker"))
        confidences["idle_worker"] = idle_ratio

        clock_key = (
            "day_night_clock"
            if "day_night_clock" in self.profile.rois
            else ("clock" if "clock" in self.profile.rois else None)
        )
        day_night_phase: DayNightPhase = (
            self._parse_day_night_clock(self.profile.crop(bgr, clock_key))
            if clock_key is not None
            else "unknown"
        )

        valid_hud_signals = sum(
            (
                gold is not None,
                lumber is not None,
                food_used is not None,
                upkeep != UpkeepLevel.UNKNOWN,
            )
        )
        in_game = valid_hud_signals >= 2

        state = GameState(
            in_game=in_game,
            gold=gold,
            lumber=lumber,
            food_used=food_used,
            food_max=food_max,
            upkeep=upkeep,
            idle_worker=idle_worker,
            heroes=heroes,
        )
        return HUDParseResult(
            state=state,
            confidences=confidences,
            day_night_phase=day_night_phase,
        )
