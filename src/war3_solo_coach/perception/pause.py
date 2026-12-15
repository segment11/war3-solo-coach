from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

_VIEWPORT_THUMB_SIZE = (64, 36)
_MINIMAP_THUMB_SIZE = (32, 32)


@dataclass(frozen=True)
class PauseObservation:
    """Screen-only pause/resume observation produced by PauseDetector."""

    is_paused: bool
    just_paused: bool = False
    just_resumed: bool = False
    backdate_seconds: float = 0.0
    reason: str = "active"


class PauseDetector:
    """Screen-only pause detector supporting visual freeze detection and manual pause toggle."""

    def __init__(
        self,
        *,
        freeze_confirm_seconds: float = 2.5,
        freeze_diff_threshold: float = 1.5,
        resume_diff_threshold: float = 3.0,
        min_elapsed_for_visual_pause: float = 5.0,
        off_game_pause_grace_seconds: float = 5.0,
    ) -> None:
        for name, val in (
            ("freeze_confirm_seconds", freeze_confirm_seconds),
            ("freeze_diff_threshold", freeze_diff_threshold),
            ("resume_diff_threshold", resume_diff_threshold),
            ("min_elapsed_for_visual_pause", min_elapsed_for_visual_pause),
            ("off_game_pause_grace_seconds", off_game_pause_grace_seconds),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val}")

        self.freeze_confirm_seconds: float = float(freeze_confirm_seconds)
        self.freeze_diff_threshold: float = float(freeze_diff_threshold)
        self.resume_diff_threshold: float = float(resume_diff_threshold)
        self.min_elapsed_for_visual_pause: float = float(min_elapsed_for_visual_pause)
        self.off_game_pause_grace_seconds: float = float(off_game_pause_grace_seconds)

        self.has_seen_activity: bool = False
        self._is_paused: bool = False
        self._manual_paused: bool = False
        self._just_toggled_pause: bool = False
        self._just_toggled_resume: bool = False
        self._frozen_since: float | None = None
        self._off_game_since: float | None = None
        self._prev_vp: np.ndarray | None = None
        self._prev_mm: np.ndarray | None = None
        self._prev_resources: tuple[int | None, int | None, int | None] | None = None

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    def notify_capture_gap(self) -> None:
        """Clear diff baseline and pending freeze timer across capture outages (e.g. minimize)."""
        self._frozen_since = None
        self._off_game_since = None
        self._prev_vp = None
        self._prev_mm = None
        self._prev_resources = None

    def reset(self) -> None:
        self.has_seen_activity = False
        self._is_paused = False
        self._manual_paused = False
        self._just_toggled_pause = False
        self._just_toggled_resume = False
        self._frozen_since = None
        self._off_game_since = None
        self._prev_vp = None
        self._prev_mm = None
        self._prev_resources = None

    def toggle_manual_pause(self) -> bool:
        """Immediately flip manual pause state and re-baseline the next frame."""
        self._is_paused = not self._is_paused
        self._manual_paused = self._is_paused
        self._just_toggled_pause = self._is_paused
        self._just_toggled_resume = not self._is_paused
        self._frozen_since = None
        self._off_game_since = None
        self._prev_vp = None
        self._prev_mm = None
        self._prev_resources = None
        return self._is_paused

    @staticmethod
    def _to_gray_thumb(
        frame_bgr: np.ndarray | None,
        size: tuple[int, int],
    ) -> np.ndarray | None:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
            return None
        if frame_bgr.ndim == 3:
            if frame_bgr.shape[2] < 3:
                return None
            bgr = frame_bgr[:, :, :3] if frame_bgr.shape[2] > 3 else frame_bgr
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        elif frame_bgr.ndim == 2:
            gray = frame_bgr
        else:
            return None
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _mean_abs_diff(curr: np.ndarray | None, prev: np.ndarray | None) -> float | None:
        if curr is None or prev is None or curr.shape != prev.shape:
            return None
        return float(np.mean(np.abs(curr.astype(np.float32) - prev.astype(np.float32))))

    @staticmethod
    def _resources_changed(
        curr: tuple[int | None, int | None, int | None],
        prev: tuple[int | None, int | None, int | None] | None,
    ) -> bool:
        if prev is None:
            return False
        for cur_val, prev_val in zip(curr, prev, strict=True):
            if cur_val is not None and prev_val is not None and cur_val != prev_val:
                return True
        return False

    @staticmethod
    def _merge_resources(
        curr: tuple[int | None, int | None, int | None],
        prev: tuple[int | None, int | None, int | None] | None,
    ) -> tuple[int | None, int | None, int | None]:
        if prev is None:
            return curr
        return (
            curr[0] if curr[0] is not None else prev[0],
            curr[1] if curr[1] is not None else prev[1],
            curr[2] if curr[2] is not None else prev[2],
        )

    def update(
        self,
        viewport_bgr: np.ndarray | None,
        minimap_bgr: np.ndarray | None,
        *,
        now: float,
        in_game: bool,
        elapsed_seconds: float = 0.0,
        gold: int | None = None,
        lumber: int | None = None,
        food_used: int | None = None,
    ) -> PauseObservation:
        if not math.isfinite(now):
            raise ValueError(f"now must be finite, got {now}")

        vp_thumb = self._to_gray_thumb(viewport_bgr, _VIEWPORT_THUMB_SIZE)
        mm_thumb = self._to_gray_thumb(minimap_bgr, _MINIMAP_THUMB_SIZE)
        resources = (gold, lumber, food_used)

        if not in_game:
            self._frozen_since = None
            self._prev_vp = None
            self._prev_mm = None
            self._prev_resources = None

            if self._just_toggled_pause:
                self._just_toggled_pause = False
                self._off_game_since = now
                return PauseObservation(
                    is_paused=True,
                    just_paused=True,
                    backdate_seconds=0.0,
                    reason="manual_key",
                )
            if self._just_toggled_resume:
                self._just_toggled_resume = False
                self._off_game_since = None
                return PauseObservation(
                    is_paused=False,
                    just_resumed=True,
                    backdate_seconds=0.0,
                    reason="manual_key",
                )
            if self._is_paused:
                if self._off_game_since is None:
                    self._off_game_since = now
                if max(0.0, now - self._off_game_since) >= self.off_game_pause_grace_seconds:
                    self._manual_paused = False
                    self._is_paused = False
                    self._off_game_since = None
                    return PauseObservation(is_paused=False, reason="off_game_timeout")
                return PauseObservation(
                    is_paused=True,
                    reason="manual_key" if self._manual_paused else "visual_freeze",
                )
            self._off_game_since = None
            return PauseObservation(is_paused=False, reason="off_game")

        self._off_game_since = None

        if self._just_toggled_pause:
            self._just_toggled_pause = False
            self._frozen_since = None
            self._prev_vp = vp_thumb
            self._prev_mm = mm_thumb
            self._prev_resources = resources
            return PauseObservation(
                is_paused=True,
                just_paused=True,
                backdate_seconds=0.0,
                reason="manual_key",
            )

        if self._just_toggled_resume:
            self._just_toggled_resume = False
            self._frozen_since = None
            self._prev_vp = vp_thumb
            self._prev_mm = mm_thumb
            self._prev_resources = resources
            return PauseObservation(
                is_paused=False,
                just_resumed=True,
                backdate_seconds=0.0,
                reason="manual_key",
            )

        vp_diff = self._mean_abs_diff(vp_thumb, self._prev_vp)
        mm_diff = self._mean_abs_diff(mm_thumb, self._prev_mm)
        resources_changed = self._resources_changed(resources, self._prev_resources)

        has_motion = (vp_diff is not None and vp_diff > self.resume_diff_threshold) or (
            mm_diff is not None and mm_diff > self.resume_diff_threshold
        )
        has_activity_now = has_motion or resources_changed
        if has_activity_now:
            self.has_seen_activity = True

        self._prev_vp = vp_thumb
        self._prev_mm = mm_thumb
        self._prev_resources = self._merge_resources(resources, self._prev_resources)

        if self._is_paused:
            if has_activity_now:
                self._is_paused = False
                self._manual_paused = False
                self._frozen_since = None
                return PauseObservation(
                    is_paused=False,
                    just_resumed=True,
                    backdate_seconds=0.0,
                    reason="visual_resume",
                )
            return PauseObservation(
                is_paused=True,
                reason="manual_key" if self._manual_paused else "visual_freeze",
            )

        has_visual_sample = vp_diff is not None or mm_diff is not None
        visually_frozen = (
            has_visual_sample
            and (vp_diff is None or vp_diff <= self.freeze_diff_threshold)
            and (mm_diff is None or mm_diff <= self.freeze_diff_threshold)
        )

        if (
            self.has_seen_activity
            and elapsed_seconds >= self.min_elapsed_for_visual_pause
            and visually_frozen
            and not resources_changed
        ):
            if self._frozen_since is None:
                self._frozen_since = now
            else:
                frozen_duration = max(0.0, now - self._frozen_since)
                if frozen_duration >= self.freeze_confirm_seconds:
                    self._is_paused = True
                    self._manual_paused = False
                    self._frozen_since = None
                    return PauseObservation(
                        is_paused=True,
                        just_paused=True,
                        backdate_seconds=frozen_duration,
                        reason="visual_freeze",
                    )
        else:
            self._frozen_since = None

        return PauseObservation(is_paused=False, reason="active")
