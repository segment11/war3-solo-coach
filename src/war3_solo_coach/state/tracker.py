from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING, Literal

from war3_solo_coach.capture.base import MapCreepProfile
from war3_solo_coach.state.models import (
    ActivityState,
    CampStatus,
    CreepCampState,
    GameState,
    OpponentPosture,
    UpkeepLevel,
)

if TYPE_CHECKING:
    from war3_solo_coach.perception.minimap import MinimapAnalysis

_VALID_RACES = frozenset({"undead", "night_elf", "orc", "human"})
_MIN_LUMBER_SPAN_SECONDS = 15.0
_MORPH_SPEND_THRESHOLD = 40
_EARLY_MID_FLOAT_GOLD_THRESHOLD = 500
_LATE_FLOAT_GOLD_THRESHOLD = 750
_LATE_PHASE_SECONDS = 600.0
_DAY_NIGHT_HALF_CYCLE_SECONDS = 240.0
_DAY_NIGHT_MIN_SNAP_DRIFT_SECONDS = 3.0
_DAY_NIGHT_MAX_SNAP_DRIFT_SECONDS = 45.0
_DAY_NIGHT_CONFIRM_FRAMES = 2
_OPENING_RESET_MIN_ELAPSED_SECONDS = 120.0
_OPENING_RESET_CONFIRM_FRAMES = 2


class MatchTracker:
    """Maintains match lifecycle, rolling lumber rate, unspent food drops, floating gold, and camps."""

    def __init__(
        self,
        player_race: str = "night_elf",
        map_profile: MapCreepProfile | None = None,
        lumber_window_seconds: float = 40.0,
        off_game_reset_seconds: float = 10.0,
    ) -> None:
        normalized_race = player_race.strip().lower()
        if normalized_race not in _VALID_RACES:
            raise ValueError(
                f"Unsupported player_race {player_race!r}; expected one of {sorted(_VALID_RACES)}"
            )
        if not math.isfinite(lumber_window_seconds) or lumber_window_seconds < _MIN_LUMBER_SPAN_SECONDS:
            raise ValueError(
                f"lumber_window_seconds must be finite and >= {_MIN_LUMBER_SPAN_SECONDS}, got {lumber_window_seconds}"
            )
        if not math.isfinite(off_game_reset_seconds) or off_game_reset_seconds < 0.0:
            raise ValueError(
                f"off_game_reset_seconds must be non-negative and finite, got {off_game_reset_seconds}"
            )

        self.player_race: str = normalized_race
        self.map_profile: MapCreepProfile | None = map_profile
        self.lumber_window_seconds: float = float(lumber_window_seconds)
        self.off_game_reset_seconds: float = float(off_game_reset_seconds)

        self.match_start_ts: float | None = None
        self.elapsed_seconds: float = 0.0
        self.is_paused: bool = False
        self.reset_count: int = 0
        self.opponent_posture: OpponentPosture = OpponentPosture.UNKNOWN
        self.enemy_race: str | None = None
        self.camps: dict[str, CreepCampState] = {}

        self._paused_seconds: float = 0.0
        self._clock_offset_seconds: float = 0.0
        self._had_capture_gap: bool = False
        self._confirmed_day_night: Literal["day", "night"] | None = None
        self._pending_day_night: Literal["day", "night"] | None = None
        self._pending_day_night_streak: int = 0
        self._opening_signature_streak: int = 0

        self._last_seen_ts: float | None = None
        self._off_game_since: float | None = None
        self._last_in_game_ts: float | None = None
        self._need_lumber_rebaseline: bool = False
        self._prev_gold: int | None = None
        self._prev_lumber: int | None = None
        self._prev_lumber_ts: float | None = None
        self._prev_food_used: int | None = None
        self._lumber_intervals: deque[tuple[float, float, int]] = deque()
        self._unspent_food_drops: int = 0
        self._floating_gold_seconds: float = 0.0

        self.camps = self._seed_camps()

    def _seed_camps(self) -> dict[str, CreepCampState]:
        if self.map_profile is None:
            return {}
        return {
            camp.camp_id: CreepCampState(
                camp_id=camp.camp_id,
                tier=camp.tier,
                quadrant=camp.quadrant,
                status=CampStatus.ALIVE,
                last_seen_s=0.0,
            )
            for camp in self.map_profile.camps
        }

    def _copy_camps(self) -> dict[str, CreepCampState]:
        return {camp_id: camp.model_copy() for camp_id, camp in self.camps.items()}

    def set_map_profile(self, map_profile: MapCreepProfile | None) -> None:
        self.map_profile = map_profile
        self.camps = self._seed_camps()

    def set_opponent_posture(self, posture: OpponentPosture) -> None:
        self.opponent_posture = OpponentPosture(posture)

    def set_enemy_race(self, race: str) -> None:
        cleaned = race.strip().lower()
        self.enemy_race = cleaned or None

    def notify_capture_gap(self) -> None:
        """Mark a capture outage (e.g. minimized War3) so next active tick has dt=0 for floating gold."""
        self._had_capture_gap = True
        self._need_lumber_rebaseline = True

    def preview_elapsed(self, now: float) -> float:
        """Preview active-only match elapsed seconds at `now` without mutating state."""
        if not math.isfinite(now):
            raise ValueError(f"now must be finite, got {now}")
        if self.match_start_ts is None:
            return 0.0
        if self.is_paused:
            return self.elapsed_seconds
        effective_now = (
            self._last_seen_ts
            if (self._last_seen_ts is not None and now < self._last_seen_ts)
            else now
        )
        return max(
            0.0,
            effective_now - self.match_start_ts - self._paused_seconds + self._clock_offset_seconds,
        )

    def reset(self) -> None:
        self.reset_count += 1
        self.match_start_ts = None
        self.elapsed_seconds = 0.0
        self.is_paused = False
        self.opponent_posture = OpponentPosture.UNKNOWN
        self.enemy_race = None
        self.camps = self._seed_camps()

        self._paused_seconds = 0.0
        self._clock_offset_seconds = 0.0
        self._had_capture_gap = False
        self._confirmed_day_night = None
        self._pending_day_night = None
        self._pending_day_night_streak = 0
        self._opening_signature_streak = 0

        self._last_seen_ts = None
        self._off_game_since = None
        self._last_in_game_ts = None
        self._need_lumber_rebaseline = False
        self._prev_gold = None
        self._prev_lumber = None
        self._prev_lumber_ts = None
        self._prev_food_used = None
        self._lumber_intervals.clear()
        self._unspent_food_drops = 0
        self._floating_gold_seconds = 0.0

    @staticmethod
    def _is_opening_signature(raw_state: GameState) -> bool:
        return (
            raw_state.gold is not None
            and 400 <= raw_state.gold <= 550
            and raw_state.lumber is not None
            and raw_state.lumber <= 180
            and raw_state.food_used is not None
            and raw_state.food_used <= 6
            and raw_state.food_max is not None
            and raw_state.food_max <= 12
        )

    def _calibrate_day_night_clock(
        self,
        day_night_phase: Literal["day", "night", "unknown"],
    ) -> None:
        if day_night_phase not in ("day", "night"):
            self._pending_day_night = None
            self._pending_day_night_streak = 0
            return

        if self._confirmed_day_night is None:
            self._confirmed_day_night = day_night_phase
            self._pending_day_night = None
            self._pending_day_night_streak = 0
            return

        if day_night_phase == self._confirmed_day_night:
            self._pending_day_night = None
            self._pending_day_night_streak = 0
            return

        if self._pending_day_night == day_night_phase:
            self._pending_day_night_streak += 1
        else:
            self._pending_day_night = day_night_phase
            self._pending_day_night_streak = 1

        if self._pending_day_night_streak < _DAY_NIGHT_CONFIRM_FRAMES:
            return

        prev_phase = self._confirmed_day_night
        self._confirmed_day_night = day_night_phase
        self._pending_day_night = None
        self._pending_day_night_streak = 0

        if prev_phase == "day" and day_night_phase == "night":
            # Odd multiples of 240s: 240, 720, 1200, ...
            k = max(0, round((self.elapsed_seconds / _DAY_NIGHT_HALF_CYCLE_SECONDS - 1.0) / 2.0))
            target_s = (2 * k + 1) * _DAY_NIGHT_HALF_CYCLE_SECONDS
        elif prev_phase == "night" and day_night_phase == "day":
            # Even positive multiples of 240s: 480, 960, 1440, ...
            k = max(1, round(self.elapsed_seconds / (2.0 * _DAY_NIGHT_HALF_CYCLE_SECONDS)))
            target_s = 2 * k * _DAY_NIGHT_HALF_CYCLE_SECONDS
        else:
            return

        drift = target_s - self.elapsed_seconds
        if _DAY_NIGHT_MIN_SNAP_DRIFT_SECONDS <= abs(drift) <= _DAY_NIGHT_MAX_SNAP_DRIFT_SECONDS:
            self._clock_offset_seconds += drift
            self.elapsed_seconds = target_s

    def _compute_lumber_rate(self, now: float) -> float | None:
        cutoff = now - self.lumber_window_seconds
        while self._lumber_intervals and (
            self._lumber_intervals[0][1] <= cutoff
            or self._lumber_intervals[0][0] < cutoff
        ):
            self._lumber_intervals.popleft()

        if not self._lumber_intervals:
            return None

        observed_span = sum(end - start for start, end, _ in self._lumber_intervals)
        if observed_span < _MIN_LUMBER_SPAN_SECONDS:
            return None

        span = max(_MIN_LUMBER_SPAN_SECONDS, observed_span)
        total_positive = sum(delta for _, _, delta in self._lumber_intervals)
        return total_positive * 60.0 / span

    def update(
        self,
        raw_state: GameState,
        now: float,
        minimap_analysis: MinimapAnalysis | None = None,
        *,
        is_paused: bool = False,
        pause_backdate_seconds: float = 0.0,
        day_night_phase: Literal["day", "night", "unknown"] = "unknown",
    ) -> GameState:
        if not math.isfinite(now):
            raise ValueError(f"now must be finite, got {now}")
        if not math.isfinite(pause_backdate_seconds) or pause_backdate_seconds < 0.0:
            raise ValueError(
                f"pause_backdate_seconds must be finite and non-negative, got {pause_backdate_seconds}"
            )

        # Clamp backwards timestamps during an active match so clocks and windows never regress.
        if self.match_start_ts is not None and self._last_seen_ts is not None and now < self._last_seen_ts:
            now = self._last_seen_ts

        # Active match paused: freeze active clock, suppress off-game reset, freeze floating gold.
        if is_paused and (self.match_start_ts is not None or raw_state.in_game):
            if self.match_start_ts is None:
                self.match_start_ts = now
                self._last_seen_ts = now
                self.is_paused = True
                self._need_lumber_rebaseline = True
                self._off_game_since = None
                self.elapsed_seconds = 0.0
            else:
                tick_gap = max(0.0, now - self._last_seen_ts) if self._last_seen_ts is not None else 0.0
                if not self.is_paused:
                    raw_elapsed = max(
                        0.0,
                        now - self.match_start_ts - self._paused_seconds + self._clock_offset_seconds,
                    )
                    delta_pause = min(max(float(pause_backdate_seconds), tick_gap), raw_elapsed)
                    self._paused_seconds += delta_pause
                else:
                    self._paused_seconds += tick_gap

                self._last_seen_ts = now
                self.is_paused = True
                self._need_lumber_rebaseline = True
                self._off_game_since = None
                self.elapsed_seconds = max(
                    0.0,
                    now - self.match_start_ts - self._paused_seconds + self._clock_offset_seconds,
                )
            return raw_state.model_copy(
                update={
                    "in_game": raw_state.in_game,
                    "is_paused": True,
                    "elapsed_seconds": self.elapsed_seconds,
                    "player_race": self.player_race,
                    "enemy_race": self.enemy_race,
                    "opponent_posture": self.opponent_posture,
                    "lumber_rate_per_min": None,
                    "unspent_food_drops": self._unspent_food_drops,
                    "floating_gold_seconds": self._floating_gold_seconds,
                    "camps": self._copy_camps(),
                }
            )

        if not raw_state.in_game:
            if self.match_start_ts is not None:
                if self.is_paused:
                    if self._last_seen_ts is not None:
                        self._paused_seconds += max(0.0, now - self._last_seen_ts)
                    self.is_paused = False
                    self._need_lumber_rebaseline = True
                self._last_seen_ts = now
                if self._off_game_since is None:
                    self._off_game_since = now
                if (now - self._off_game_since) >= self.off_game_reset_seconds:
                    self.reset()
            return raw_state.model_copy(
                update={
                    "in_game": False,
                    "is_paused": False,
                    "elapsed_seconds": self.elapsed_seconds,
                    "player_race": self.player_race,
                    "enemy_race": self.enemy_race,
                    "opponent_posture": self.opponent_posture,
                    "lumber_rate_per_min": None,
                    "unspent_food_drops": self._unspent_food_drops,
                    "floating_gold_seconds": self._floating_gold_seconds,
                    "camps": self._copy_camps(),
                }
            )

        # 1. Match lifecycle & active-only elapsed clock
        was_paused = self.is_paused
        if was_paused:
            if self._last_seen_ts is not None:
                self._paused_seconds += max(0.0, now - self._last_seen_ts)
            self.is_paused = False
            self._need_lumber_rebaseline = True

        # Brief off-game (< off_game_reset_seconds, e.g. Alt-Tab or HUD dropout) keeps the live
        # War3 match clock running while pausing dt for floating-gold and re-baselining lumber
        # intervals so cross-gap samples cannot distort rolling rates.
        was_off_game = self._off_game_since is not None
        self._off_game_since = None
        if was_off_game:
            self._need_lumber_rebaseline = True

        had_capture_gap = self._had_capture_gap
        self._had_capture_gap = False
        if had_capture_gap:
            self._need_lumber_rebaseline = True

        if self.match_start_ts is None:
            self.match_start_ts = now
            self._last_in_game_ts = now
            dt = 0.0
        else:
            dt = (
                0.0
                if (was_off_game or was_paused or had_capture_gap or self._last_in_game_ts is None)
                else max(0.0, now - self._last_in_game_ts)
            )
            self._last_in_game_ts = now

        self._last_seen_ts = now
        self.elapsed_seconds = max(
            0.0,
            now - self.match_start_ts - self._paused_seconds + self._clock_offset_seconds,
        )

        # New-match opening signature auto-reset (catches returning from minimize straight into a new round)
        if self.elapsed_seconds >= _OPENING_RESET_MIN_ELAPSED_SECONDS and self._is_opening_signature(
            raw_state
        ):
            self._opening_signature_streak += 1
            if self._opening_signature_streak >= _OPENING_RESET_CONFIRM_FRAMES:
                self.reset()
                self.match_start_ts = now
                self._last_in_game_ts = now
                self._last_seen_ts = now
                self.elapsed_seconds = 0.0
                dt = 0.0
        else:
            self._opening_signature_streak = 0

        # Day/Night clock anti-drift calibration
        self._calibrate_day_night_clock(day_night_phase)

        prev_gold = self._prev_gold
        prev_lumber = self._prev_lumber
        prev_food_used = self._prev_food_used

        # 2. Rolling lumber rate (ignores spending drops and re-baselines across pauses/long gaps)
        if raw_state.lumber is not None:
            lumber_gap = (now - self._prev_lumber_ts) if self._prev_lumber_ts is not None else 0.0
            if self._need_lumber_rebaseline or lumber_gap > self.lumber_window_seconds:
                if lumber_gap > self.lumber_window_seconds:
                    self._lumber_intervals.clear()
                self._need_lumber_rebaseline = False
                self._prev_lumber = raw_state.lumber
                self._prev_lumber_ts = now
            else:
                if prev_lumber is not None and self._prev_lumber_ts is not None and now > self._prev_lumber_ts:
                    positive_delta = max(0, raw_state.lumber - prev_lumber)
                    self._lumber_intervals.append((self._prev_lumber_ts, now, positive_delta))
                self._prev_lumber = raw_state.lumber
                self._prev_lumber_ts = now

        lumber_rate = self._compute_lumber_rate(now)

        # 3. Unspent food drops (unit/worker death vs building morph; requires observable gold or lumber)
        if prev_food_used is not None and raw_state.food_used is not None and raw_state.food_used < prev_food_used:
            gold_observable = prev_gold is not None and raw_state.gold is not None
            lumber_observable = prev_lumber is not None and raw_state.lumber is not None
            if gold_observable or lumber_observable:
                gold_spent = max(0, prev_gold - raw_state.gold) if (gold_observable and prev_gold is not None and raw_state.gold is not None) else 0
                lumber_spent = max(0, prev_lumber - raw_state.lumber) if (lumber_observable and prev_lumber is not None and raw_state.lumber is not None) else 0
                if gold_spent < _MORPH_SPEND_THRESHOLD and lumber_spent < _MORPH_SPEND_THRESHOLD:
                    self._unspent_food_drops += prev_food_used - raw_state.food_used

        if raw_state.gold is not None:
            self._prev_gold = raw_state.gold
        if raw_state.food_used is not None:
            self._prev_food_used = raw_state.food_used

        # 4. Floating gold timer with 48-50 No-Upkeep banking exemption (tolerant of 1-frame food OCR dropout)
        threshold = (
            _EARLY_MID_FLOAT_GOLD_THRESHOLD
            if self.elapsed_seconds < _LATE_PHASE_SECONDS
            else _LATE_FLOAT_GOLD_THRESHOLD
        )
        effective_food_used = raw_state.food_used if raw_state.food_used is not None else self._prev_food_used
        is_upkeep_banking = (
            effective_food_used is not None
            and 48 <= effective_food_used <= 50
            and raw_state.upkeep == UpkeepLevel.NONE
        )
        if raw_state.gold is not None:
            if is_upkeep_banking or raw_state.gold < threshold:
                self._floating_gold_seconds = 0.0
            else:
                self._floating_gold_seconds += dt

        # 5. Creep camp tracking from minimap dot visibility
        if minimap_analysis is not None and minimap_analysis.camp_dot_visible:
            effective_cam_quadrant = minimap_analysis.camera_quadrant or raw_state.camera_quadrant
            for camp_id, visible in minimap_analysis.camp_dot_visible.items():
                camp = self.camps.get(camp_id)
                if camp is None:
                    continue
                if visible:
                    camp.status = CampStatus.ALIVE
                    camp.last_seen_s = self.elapsed_seconds
                elif camp.status == CampStatus.ALIVE:
                    if effective_cam_quadrant == camp.quadrant or (
                        effective_cam_quadrant is None and raw_state.activity == ActivityState.MF_CREEPING
                    ):
                        camp.status = CampStatus.CLEARED_BY_ME
                    else:
                        camp.status = CampStatus.CLEARED_BY_ENEMY

        camera_quadrant = (
            raw_state.camera_quadrant
            if raw_state.camera_quadrant is not None
            else (minimap_analysis.camera_quadrant if minimap_analysis is not None else None)
        )
        minimap_events = (
            list(raw_state.minimap_events)
            if raw_state.minimap_events
            else (list(minimap_analysis.events) if minimap_analysis is not None else [])
        )

        # 6. Return enriched GameState
        return raw_state.model_copy(
            update={
                "in_game": True,
                "is_paused": False,
                "elapsed_seconds": self.elapsed_seconds,
                "player_race": self.player_race,
                "enemy_race": self.enemy_race,
                "opponent_posture": self.opponent_posture,
                "camera_quadrant": camera_quadrant,
                "minimap_events": minimap_events,
                "lumber_rate_per_min": lumber_rate,
                "unspent_food_drops": self._unspent_food_drops,
                "floating_gold_seconds": self._floating_gold_seconds,
                "camps": self._copy_camps(),
            }
        )
