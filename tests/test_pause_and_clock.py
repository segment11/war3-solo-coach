from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from war3_solo_coach.app import CoachApp
from war3_solo_coach.capture.base import (
    FrameSource,
    HUDProfile,
    load_hud_profile,
)
from war3_solo_coach.config import AppConfig, SpeechConfig, load_config
from war3_solo_coach.perception import ActivityObservation, HUDParser, PauseDetector, PauseObservation
from war3_solo_coach.state.models import (
    ActivityState,
    AlertPriority,
    GameState,
    OpponentPosture,
    UpkeepLevel,
    VoiceAlert,
)
from war3_solo_coach.state.playbook import load_playbook
from war3_solo_coach.state.store import SessionStore
from war3_solo_coach.state.tracker import MatchTracker
from war3_solo_coach.voice.hotkeys import HotkeyBridge, normalize_pynput_key
from war3_solo_coach.voice.queue import SpeechQueue
from war3_solo_coach.voice.quick_response import QuickResponseController
from war3_solo_coach.voice.tts import ConsoleTTSBackend, collect_cacheable_phrases

REPO_ROOT = Path(__file__).resolve().parent.parent


def _draw_roi_text(
    frame: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
    text: str,
    color_bgr: tuple[int, int, int],
    font_scale: float = 0.65,
    thickness: int = 1,
) -> None:
    x1, y1, x2, y2 = roi_bounds
    frame[y1:y2, x1:x2] = (12, 12, 12)
    h = y2 - y1
    cv2.putText(
        frame,
        text,
        (x1 + 4, y1 + h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color_bgr,
        thickness,
        cv2.LINE_AA,
    )


def _render_game_frame(
    profile: HUDProfile,
    *,
    gold: int = 350,
    lumber: int = 120,
    food_text: str = "12/20",
    viewport_fill: tuple[int, int, int] = (30, 40, 30),
    clock_fill: tuple[int, int, int] | None = None,
) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (12, 14, 16), dtype=np.uint8)
    _draw_roi_text(frame, profile.rois["gold"].to_pixels(1920, 1080), str(gold), (0, 215, 255))
    _draw_roi_text(frame, profile.rois["lumber"].to_pixels(1920, 1080), str(lumber), (240, 240, 240))
    _draw_roi_text(frame, profile.rois["food"].to_pixels(1920, 1080), food_text, (245, 245, 245))
    _draw_roi_text(
        frame,
        profile.rois["upkeep"].to_pixels(1920, 1080),
        "No Upkeep",
        (30, 210, 30),
        thickness=2,
    )
    if "viewport" in profile.rois:
        vx1, vy1, vx2, vy2 = profile.rois["viewport"].to_pixels(1920, 1080)
        frame[vy1:vy2, vx1:vx2] = viewport_fill
    if clock_fill is not None:
        clock_key = "day_night_clock" if "day_night_clock" in profile.rois else "clock"
        if clock_key in profile.rois:
            cx1, cy1, cx2, cy2 = profile.rois[clock_key].to_pixels(1920, 1080)
            frame[cy1:cy2, cx1:cx2] = clock_fill
    return frame


class _ListFrameSource(FrameSource):
    def __init__(self, frames: list[np.ndarray | None]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.closed = False

    def grab(self) -> np.ndarray | None:
        if self._idx >= len(self._frames):
            return None
        frame = self._frames[self._idx]
        self._idx += 1
        return frame

    def close(self) -> None:
        self.closed = True


class _CountingStrategist:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.detected_enemy_race: str | None = None
        self.detected_posture: OpponentPosture | None = None
        self.memory_notes: list[str] = []
        self.reset_calls: int = 0

    def add_memory_note(self, note: str) -> None:
        self.memory_notes.append(note)

    def reset(self) -> None:
        self.reset_calls += 1
        self.detected_enemy_race = None
        self.detected_posture = None
        self.memory_notes.clear()

    async def advise(
        self,
        state: GameState,
        frame_bgr: np.ndarray | None = None,
        *,
        trigger_reason: str = "periodic",
        user_question: str | None = None,
        recent_weaknesses: dict[str, int] | None = None,
        now: float = 0.0,
    ) -> VoiceAlert | None:
        self.calls.append(
            {
                "trigger_reason": trigger_reason,
                "user_question": user_question,
                "elapsed_seconds": state.elapsed_seconds,
                "now": now,
            }
        )
        return None

    async def aclose(self) -> None:
        return None


def _make_config(tmp_path: Path, *, race: str = "night_elf", language: str = "en") -> AppConfig:
    return AppConfig(
        language=language,
        race=race,
        profile=str(REPO_ROOT / "profiles/classic_16x9.yaml"),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        log_dir=str(tmp_path / "logs"),
        db_path=str(tmp_path / "coach.db"),
        knowledge_path=str(REPO_ROOT / "knowledge/war3-solo-coach.md"),
    )


# ---------------------------------------------------------------------------
# 1. PauseDetector tests
# ---------------------------------------------------------------------------


def test_pause_detector_static_synthetic_frames_never_falsely_pause() -> None:
    detector = PauseDetector(freeze_confirm_seconds=2.5, min_elapsed_for_visual_pause=5.0)
    vp = np.full((360, 640, 3), 40, dtype=np.uint8)
    mm = np.full((128, 128, 3), 25, dtype=np.uint8)

    for step in range(25):
        t = float(step)
        obs = detector.update(
            vp,
            mm,
            now=t,
            in_game=True,
            elapsed_seconds=t,
            gold=300,
            lumber=120,
            food_used=20,
        )
        assert isinstance(obs, PauseObservation)
        assert obs.is_paused is False
        assert obs.just_paused is False
        assert detector.has_seen_activity is False


def test_pause_detector_motion_then_freeze_backdates_and_resumes_on_motion_or_resources() -> None:
    detector = PauseDetector(
        freeze_confirm_seconds=2.5,
        freeze_diff_threshold=1.5,
        resume_diff_threshold=3.0,
        min_elapsed_for_visual_pause=5.0,
    )
    vp_a = np.full((360, 640, 3), 30, dtype=np.uint8)
    vp_b = np.full((360, 640, 3), 90, dtype=np.uint8)
    vp_c = np.full((360, 640, 3), 150, dtype=np.uint8)
    mm = np.full((128, 128, 3), 20, dtype=np.uint8)

    # Observe real motion -> has_seen_activity becomes True
    detector.update(vp_a, mm, now=1.0, in_game=True, elapsed_seconds=1.0, gold=500, lumber=0, food_used=5)
    obs_move = detector.update(
        vp_b, mm, now=10.0, in_game=True, elapsed_seconds=10.0, gold=500, lumber=0, food_used=5
    )
    assert obs_move.is_paused is False
    assert detector.has_seen_activity is True

    # Freeze starts at t=10.5 (identical to vp_b)
    for t in (10.5, 11.0, 11.5, 12.0, 12.5):
        obs = detector.update(
            vp_b, mm, now=t, in_game=True, elapsed_seconds=t, gold=500, lumber=0, food_used=5
        )
        assert obs.is_paused is False

    # At t=13.0 -> frozen for 2.5s -> enters visual freeze pause with backdate >= 2.5
    obs_pause = detector.update(
        vp_b, mm, now=13.0, in_game=True, elapsed_seconds=13.0, gold=500, lumber=0, food_used=5
    )
    assert obs_pause.is_paused is True
    assert obs_pause.just_paused is True
    assert obs_pause.backdate_seconds == pytest.approx(2.5)
    assert obs_pause.reason == "visual_freeze"

    # Subsequent frozen frame stays paused without re-emitting just_paused
    obs_still = detector.update(
        vp_b, mm, now=14.0, in_game=True, elapsed_seconds=10.5, gold=500, lumber=0, food_used=5
    )
    assert obs_still.is_paused is True
    assert obs_still.just_paused is False
    assert obs_still.backdate_seconds == pytest.approx(0.0)

    # Visual motion resumes immediately
    obs_resume = detector.update(
        vp_c, mm, now=14.5, in_game=True, elapsed_seconds=10.5, gold=500, lumber=0, food_used=5
    )
    assert obs_resume.is_paused is False
    assert obs_resume.just_resumed is True
    assert obs_resume.reason == "visual_resume"

    # Freeze again, then resume purely via resource change (even if frame is static)
    detector.update(vp_c, mm, now=20.0, in_game=True, elapsed_seconds=16.0, gold=500, lumber=0, food_used=5)
    obs_pause2 = detector.update(
        vp_c, mm, now=22.5, in_game=True, elapsed_seconds=18.5, gold=500, lumber=0, food_used=5
    )
    assert obs_pause2.is_paused is True
    obs_res_resume = detector.update(
        vp_c, mm, now=23.0, in_game=True, elapsed_seconds=16.0, gold=510, lumber=0, food_used=5
    )
    assert obs_res_resume.is_paused is False
    assert obs_res_resume.just_resumed is True
    assert obs_res_resume.reason == "visual_resume"


def test_pause_detector_manual_toggle_pauses_and_visual_motion_auto_resumes() -> None:
    detector = PauseDetector()
    vp_pre = np.full((180, 320, 3), 25, dtype=np.uint8)
    vp_paused_banner = np.full((180, 320, 3), 95, dtype=np.uint8)
    vp_resumed = np.full((180, 320, 3), 165, dtype=np.uint8)
    mm = np.full((64, 64, 4), 40, dtype=np.uint8)  # BGRA 4-channel safety check

    detector.update(vp_pre, mm, now=5.0, in_game=True, elapsed_seconds=5.0, gold=200, lumber=50, food_used=12)

    assert detector.toggle_manual_pause() is True
    assert detector.is_paused is True

    # First frame after manual pause re-baselines (handles "Game Paused" banner popping up)
    obs_p1 = detector.update(
        vp_paused_banner, mm, now=5.5, in_game=True, elapsed_seconds=5.5, gold=200, lumber=50, food_used=12
    )
    assert obs_p1.is_paused is True
    assert obs_p1.just_paused is True
    assert obs_p1.backdate_seconds == pytest.approx(0.0)
    assert obs_p1.reason == "manual_key"

    # Still paused while banner frame is static
    obs_p2 = detector.update(
        vp_paused_banner, mm, now=8.0, in_game=True, elapsed_seconds=5.0, gold=200, lumber=50, food_used=12
    )
    assert obs_p2.is_paused is True
    assert obs_p2.reason == "manual_key"

    # Opponent unpauses -> visual motion auto-resumes even from manual pause
    obs_res = detector.update(
        vp_resumed, mm, now=8.5, in_game=True, elapsed_seconds=5.0, gold=200, lumber=50, food_used=12
    )
    assert obs_res.is_paused is False
    assert obs_res.just_resumed is True
    assert obs_res.reason == "visual_resume"

    # reset() clears all internal state cleanly
    detector.toggle_manual_pause()
    assert detector.is_paused is True
    detector.reset()
    assert detector.is_paused is False
    assert detector.has_seen_activity is False


# ---------------------------------------------------------------------------
# 2. HUDParser day/night clock observer tests
# ---------------------------------------------------------------------------


def test_hud_parser_day_night_clock_sun_moon_neutral_and_bgra() -> None:
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    parser = HUDParser(profile)

    # Warm gold/sun -> "day" (uses profile's "clock" ROI)
    day_frame = _render_game_frame(profile, clock_fill=(20, 200, 250))
    assert parser.parse(day_frame).day_night_phase == "day"

    # Cool blue/moon -> "night"
    night_frame = _render_game_frame(profile, clock_fill=(230, 130, 30))
    assert parser.parse(night_frame).day_night_phase == "night"

    # Neutral gray -> "unknown"
    neutral_frame = _render_game_frame(profile, clock_fill=(110, 110, 110))
    assert parser.parse(neutral_frame).day_night_phase == "unknown"

    # BGRA 4-channel frame safety
    bgra_day = cv2.cvtColor(day_frame, cv2.COLOR_BGR2BGRA)
    assert parser.parse(bgra_day).day_night_phase == "day"

    # Empty frame -> "unknown"
    assert parser.parse(np.empty((0, 0, 3), dtype=np.uint8)).day_night_phase == "unknown"

    # Explicit "day_night_clock" ROI name also supported
    custom_rois = dict(profile.rois)
    custom_rois["day_night_clock"] = custom_rois.pop("clock")
    custom_profile = HUDProfile(name="custom_clock", rois=custom_rois)
    custom_parser = HUDParser(custom_profile)
    assert custom_parser.parse(day_frame).day_night_phase == "day"
    assert custom_parser.parse(night_frame).day_night_phase == "night"


# ---------------------------------------------------------------------------
# 3. MatchTracker tests (active-only clock, day/night calibration, capture gap, opening reset)
# ---------------------------------------------------------------------------


def test_tracker_active_only_clock_freezes_backdates_and_avoids_off_game_reset_while_paused() -> None:
    tracker = MatchTracker(player_race="night_elf", off_game_reset_seconds=10.0)

    # Active match t=0..12.5 with floating gold accumulating
    tracker.update(GameState(in_game=True, gold=600, lumber=100, food_used=30, food_max=40), now=0.0)
    s_pre = tracker.update(GameState(in_game=True, gold=600, lumber=120, food_used=30, food_max=40), now=12.5)
    assert s_pre.elapsed_seconds == pytest.approx(12.5)
    assert s_pre.floating_gold_seconds == pytest.approx(12.5)
    assert s_pre.is_paused is False

    # Visual freeze confirmed at now=13.0 with backdate=2.5 (froze at t=10.5)
    s_p1 = tracker.update(
        GameState(in_game=True, gold=600, lumber=120, food_used=30, food_max=40),
        now=13.0,
        is_paused=True,
        pause_backdate_seconds=2.5,
    )
    assert s_p1.is_paused is True
    assert s_p1.elapsed_seconds == pytest.approx(10.5)
    assert s_p1.floating_gold_seconds == pytest.approx(12.5)

    # Stay paused for 60s (even with HUD obscured / in_game=False on F10 menu) -> NO reset, clock frozen!
    s_p2 = tracker.update(GameState(in_game=False), now=40.0, is_paused=True)
    s_p3 = tracker.update(GameState(in_game=False), now=73.0, is_paused=True)
    assert s_p2.is_paused is True
    assert s_p3.is_paused is True
    assert s_p3.elapsed_seconds == pytest.approx(10.5)
    assert tracker.match_start_ts is not None
    assert tracker.reset_count == 0

    # Resume at now=74.0 -> dt=0 for floating_gold_seconds, clock still at 10.5
    s_res = tracker.update(
        GameState(in_game=True, gold=620, lumber=120, food_used=30, food_max=40),
        now=74.0,
        is_paused=False,
    )
    assert s_res.is_paused is False
    assert s_res.elapsed_seconds == pytest.approx(10.5)
    assert s_res.floating_gold_seconds == pytest.approx(12.5)

    # Next active frame at now=76.0 -> elapsed advances by +2.0s to 12.5, floating gold +2.0s to 14.5
    s_next = tracker.update(
        GameState(in_game=True, gold=640, lumber=140, food_used=30, food_max=40),
        now=76.0,
        is_paused=False,
    )
    assert s_next.elapsed_seconds == pytest.approx(12.5)
    assert s_next.floating_gold_seconds == pytest.approx(14.5)


def test_tracker_day_night_anti_drift_calibration_debounces_and_bounds_drift() -> None:
    tracker = MatchTracker(player_race="night_elf")

    # Anchor at t=0 in "day"
    tracker.update(GameState(in_game=True), now=0.0, day_night_phase="day")
    tracker.update(GameState(in_game=True), now=230.0, day_night_phase="day")

    # 1-frame "night" glitch at t=254.0 followed by "unknown" must NOT snap
    s_g1 = tracker.update(GameState(in_game=True), now=254.0, day_night_phase="night")
    assert s_g1.elapsed_seconds == pytest.approx(254.0)
    s_unk = tracker.update(GameState(in_game=True), now=254.5, day_night_phase="unknown")
    assert s_unk.elapsed_seconds == pytest.approx(254.5)

    # 2 consecutive "night" frames -> snaps 255.0 -> 240.0
    tracker.update(GameState(in_game=True), now=254.8, day_night_phase="night")
    s_night = tracker.update(GameState(in_game=True), now=255.0, day_night_phase="night")
    assert s_night.elapsed_seconds == pytest.approx(240.0)
    assert s_night.is_night is True

    # Clock continues smoothly from 240.0 (offset = -15.0)
    s_mid = tracker.update(GameState(in_game=True), now=265.0, day_night_phase="night")
    assert s_mid.elapsed_seconds == pytest.approx(250.0)

    # At wall t=480.0 (elapsed=465.0), 2 consecutive "day" frames snap 465.0 -> 480.0
    tracker.update(GameState(in_game=True), now=479.5, day_night_phase="day")
    s_day = tracker.update(GameState(in_game=True), now=480.0, day_night_phase="day")
    assert s_day.elapsed_seconds == pytest.approx(480.0)
    assert s_day.is_night is False

    # Drift > 45s (e.g. elapsed=560 -> nearest odd multiple 720 is 160s away) is safely ignored
    tracker.update(GameState(in_game=True), now=559.5, day_night_phase="night")
    s_far = tracker.update(GameState(in_game=True), now=560.0, day_night_phase="night")
    assert s_far.elapsed_seconds == pytest.approx(560.0)


def test_tracker_notify_capture_gap_prevents_floating_gold_spike_while_keeping_elapsed() -> None:
    tracker = MatchTracker(player_race="night_elf")

    tracker.update(
        GameState(in_game=True, gold=600, lumber=100, food_used=30, food_max=40, upkeep=UpkeepLevel.NONE),
        now=100.0,
    )
    s1 = tracker.update(
        GameState(in_game=True, gold=620, lumber=120, food_used=30, food_max=40, upkeep=UpkeepLevel.NONE),
        now=105.0,
    )
    assert s1.elapsed_seconds == pytest.approx(5.0)
    assert s1.floating_gold_seconds == pytest.approx(5.0)

    # Simulate 30s minimize/restore outage
    tracker.notify_capture_gap()
    s_after = tracker.update(
        GameState(in_game=True, gold=650, lumber=180, food_used=30, food_max=40, upkeep=UpkeepLevel.NONE),
        now=135.0,
    )
    assert s_after.elapsed_seconds == pytest.approx(35.0)
    assert s_after.floating_gold_seconds == pytest.approx(5.0)

    # Subsequent tick resumes normal accumulation
    s_next = tracker.update(
        GameState(in_game=True, gold=660, lumber=190, food_used=30, food_max=40, upkeep=UpkeepLevel.NONE),
        now=137.0,
    )
    assert s_next.elapsed_seconds == pytest.approx(37.0)
    assert s_next.floating_gold_seconds == pytest.approx(7.0)


def test_tracker_opening_signature_auto_reset_requires_two_consecutive_frames() -> None:
    tracker = MatchTracker(player_race="night_elf")
    tracker.set_opponent_posture(OpponentPosture.FAST_TECH)
    tracker.set_enemy_race("orc")

    # Advance past 120s
    tracker.update(GameState(in_game=True, gold=300, lumber=200, food_used=40, food_max=50), now=0.0)
    tracker.update(GameState(in_game=True, gold=300, lumber=220, food_used=39, food_max=50), now=150.0)
    assert tracker.elapsed_seconds == pytest.approx(150.0)
    assert tracker.reset_count == 0

    # 1-frame opening-signature glitch -> ignored
    s_g1 = tracker.update(GameState(in_game=True, gold=500, lumber=0, food_used=5, food_max=10), now=151.0)
    assert s_g1.elapsed_seconds == pytest.approx(151.0)
    assert tracker.reset_count == 0

    # Normal frame clears streak
    tracker.update(GameState(in_game=True, gold=320, lumber=240, food_used=39, food_max=50), now=152.0)
    assert tracker.reset_count == 0

    # 2 consecutive opening-signature frames (real War3 1v1 melee start: 500g / 150l / 5/10) -> auto-reset!
    tracker.update(GameState(in_game=True, gold=500, lumber=150, food_used=5, food_max=10), now=153.0)
    assert tracker.reset_count == 0
    s_new = tracker.update(GameState(in_game=True, gold=490, lumber=150, food_used=5, food_max=11), now=154.0)
    assert tracker.reset_count == 1
    assert s_new.elapsed_seconds == pytest.approx(0.0)
    assert s_new.opponent_posture == OpponentPosture.UNKNOWN
    assert s_new.enemy_race is None
    assert s_new.unspent_food_drops == 0

    # Next tick advances smoothly from 0.0
    s_new2 = tracker.update(GameState(in_game=True, gold=510, lumber=160, food_used=6, food_max=12), now=156.0)
    assert s_new2.elapsed_seconds == pytest.approx(2.0)
    assert tracker.reset_count == 1


# ---------------------------------------------------------------------------
# 4. HotkeyBridge, SpeechConfig, TTS cache, and CoachApp integration tests
# ---------------------------------------------------------------------------


def test_speech_config_and_example_yaml_expose_reset_and_pause_hotkeys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WAR3_SOLO_COACH_API_KEY", raising=False)
    defaults = SpeechConfig()
    assert defaults.reset_hotkey == "f9"
    assert defaults.pause_hotkey == "pause"

    cfg = load_config(REPO_ROOT / "config.example.yaml")
    assert cfg.speech.reset_hotkey == "f9"
    assert cfg.speech.pause_hotkey == "pause"

    ne_phrases = collect_cacheable_phrases(load_playbook(REPO_ROOT / "playbooks/night_elf.yaml"))
    assert ("Match reset.", "en") in ne_phrases
    assert ("已重置对局", "zh") in ne_phrases


def test_hotkey_bridge_reset_and_pause_hotkeys_dedup_focus_and_win32_vk() -> None:
    assert normalize_pynput_key(SimpleNamespace(name="pause")) == "pause"
    assert normalize_pynput_key(SimpleNamespace(char=None, vk=0x13)) == "pause"
    assert normalize_pynput_key(SimpleNamespace(name="f9")) == "f9"

    qr = QuickResponseController()
    fg_state = [True]
    resets: list[int] = []
    pauses: list[int] = []

    bridge = HotkeyBridge(
        qr,
        reset_hotkey="f9",
        pause_hotkey="pause",
        foreground_checker=lambda: fg_state[0],
        on_reset=lambda: resets.append(1),
        on_pause_toggle=lambda: pauses.append(1),
    )

    # F9 repeat-deduplicated while held
    bridge.handle_press(SimpleNamespace(name="f9"), now_ms=100.0)
    bridge.handle_press(SimpleNamespace(name="f9"), now_ms=150.0)
    assert len(resets) == 1
    assert bridge.reset_held is True
    bridge.handle_release(SimpleNamespace(name="f9"))
    assert bridge.reset_held is False
    bridge.handle_press(SimpleNamespace(name="f9"), now_ms=200.0)
    assert len(resets) == 2

    # Pause repeat-deduplicated (both Key.pause and Win32 VK 0x13)
    bridge.handle_press(SimpleNamespace(name="pause"), now_ms=300.0)
    bridge.handle_press(SimpleNamespace(char=None, vk=0x13), now_ms=350.0)
    assert len(pauses) == 1
    assert bridge.pause_held is True
    bridge.handle_release(SimpleNamespace(name="pause"))
    assert bridge.pause_held is False

    # Suppressed when modifier held
    bridge.handle_press(SimpleNamespace(name="ctrl_l"), now_ms=400.0)
    bridge.handle_press(SimpleNamespace(name="f9"), now_ms=410.0)
    bridge.handle_press(SimpleNamespace(name="pause"), now_ms=420.0)
    assert len(resets) == 2
    assert len(pauses) == 1
    bridge.handle_release(SimpleNamespace(name="ctrl_l"))

    # Suppressed when in chat
    bridge.handle_press(SimpleNamespace(name="enter"), now_ms=500.0)
    bridge.handle_press(SimpleNamespace(name="f9"), now_ms=510.0)
    bridge.handle_press(SimpleNamespace(name="pause"), now_ms=520.0)
    assert len(resets) == 2
    assert len(pauses) == 1
    bridge.handle_press(SimpleNamespace(name="esc"), now_ms=530.0)

    # Suppressed when unfocused & held state cleared on focus loss
    bridge.handle_press(SimpleNamespace(name="pause"), now_ms=600.0)
    assert len(pauses) == 2
    assert bridge.pause_held is True
    fg_state[0] = False
    bridge.poll(now_ms=650.0)
    assert bridge.pause_held is False
    bridge.handle_press(SimpleNamespace(name="f9"), now_ms=700.0)
    assert len(resets) == 2


async def test_coach_app_f9_reset_closes_session_resets_state_and_speaks_confirmation(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    db_path = tmp_path / "reset_test.db"
    store = SessionStore(db_path)
    tts = ConsoleTTSBackend()
    strategist = _CountingStrategist()

    frame = _render_game_frame(profile, gold=300, lumber=140, food_text="38/40")

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=tts,
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
    ) as app:
        await app.process_frame(frame, elapsed_s=0.0, await_tts=True)
        await app.process_frame(frame, elapsed_s=0.5, await_tts=True)
        await app.process_frame(frame, elapsed_s=125.0, await_tts=True)

        first_sid = app.session_id
        assert first_sid is not None
        app.tracker.set_opponent_posture(OpponentPosture.FAST_TECH)
        assert len(app.reflex.fired_checkpoints) > 0

        # Trigger F9 via HotkeyBridge
        app.hotkey_bridge.handle_press(SimpleNamespace(name="f9"), now_ms=126_000.0)
        await app.process_frame(frame, elapsed_s=126.0, await_tts=True)

        assert app.session_id is None
        assert app.tracker.match_start_ts is None
        assert app.tracker.opponent_posture == OpponentPosture.UNKNOWN
        assert len(app.reflex.fired_checkpoints) == 0
        assert strategist.reset_calls >= 1
        assert ("Match reset.", "en") in tts.spoken

        # Next frame opens a fresh SQLite session
        await app.process_frame(frame, elapsed_s=127.0, await_tts=True)
        second_sid = app.session_id
        assert second_sid is not None
        assert second_sid != first_sid

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT id, result, ended_at FROM sessions WHERE id = ?",
            (first_sid,),
        ).fetchone()
        assert row is not None
        assert row["result"] == "manual_reset"
        assert row["ended_at"] is not None
    finally:
        conn.close()


async def test_coach_app_pause_hotkey_suppresses_reflex_and_periodic_vlm_until_resume(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    tts = ConsoleTTSBackend()
    strategist = _CountingStrategist()

    frame_calm = _render_game_frame(profile, gold=250, lumber=100, food_text="18/30", viewport_fill=(30, 40, 30))
    frame_alert = _render_game_frame(profile, gold=250, lumber=100, food_text="38/40", viewport_fill=(30, 40, 30))
    frame_moved = _render_game_frame(profile, gold=250, lumber=100, food_text="38/40", viewport_fill=(140, 140, 140))

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=tts,
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
    ) as app:
        # Warm up active match below periodic VLM threshold (120s)
        await app.process_frame(frame_calm, elapsed_s=0.0, await_tts=True)
        await app.process_frame(frame_calm, elapsed_s=50.0, await_tts=True)
        assert len(strategist.calls) == 0
        assert len(tts.spoken) == 0

        # Press Pause hotkey -> pauses match immediately
        app.hotkey_bridge.handle_press(SimpleNamespace(name="pause"), now_ms=51_000.0)
        # Even at wall time 180s with 38/40 food (which would trigger supply_guard + periodic VLM),
        # paused state must freeze clock at 50s and emit ZERO reflex alerts & ZERO VLM calls!
        emitted_p1 = await app.process_frame(frame_alert, elapsed_s=150.0, await_tts=True)
        emitted_p2 = await app.process_frame(frame_alert, elapsed_s=180.0, await_tts=True)
        await asyncio.sleep(0)

        assert emitted_p1 == []
        assert emitted_p2 == []
        assert app.tracker.is_paused is True
        assert app.tracker.elapsed_seconds == pytest.approx(50.0)
        assert len(tts.spoken) == 0
        assert len(strategist.calls) == 0

        # Visual motion resumes immediately -> supply_guard fires now!
        emitted_res = await app.process_frame(frame_moved, elapsed_s=181.0, await_tts=True)
        assert app.tracker.is_paused is False
        assert app.tracker.elapsed_seconds == pytest.approx(50.0)
        assert any(a.rule_id == "supply_guard" for a in emitted_res)


async def test_coach_app_run_live_capture_gap_prevents_floating_gold_spike(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")

    high_gold_frame = _render_game_frame(profile, gold=620, lumber=120, food_text="30/40")
    # 2 active frames (floating_gold = 0.5s), then 1 None (30s minimize gap), then 1 active frame
    source = _ListFrameSource([high_gold_frame, high_gold_frame, None, high_gold_frame])

    now_val = [100.0]
    step_idx = [0]

    def fake_clock() -> float:
        return now_val[0]

    async def fake_sleep(delay: float) -> None:
        step_idx[0] += 1
        # Simulate a 30s minimize window on the None iteration
        if step_idx[0] == 3:
            now_val[0] += 30.0
        else:
            now_val[0] += delay

    app = CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=ConsoleTTSBackend(),
        enable_vlm=False,
        clock=fake_clock,
        sleep=fake_sleep,
    )

    await app.run_live(max_iterations=4, idle_poll_hz=0.5)

    # Elapsed reflects full 31.0s of real match time, but floating_gold_seconds did NOT spike by 30s!
    assert app.tracker.elapsed_seconds == pytest.approx(31.0)
    assert app._last_state is not None
    assert app._last_state.floating_gold_seconds == pytest.approx(0.5)


async def test_coach_app_opening_signature_reset_closes_old_session_and_starts_new(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    db_path = tmp_path / "opening_reset.db"
    store = SessionStore(db_path)

    mid_frame = _render_game_frame(profile, gold=250, lumber=220, food_text="36/50")
    opening_frame = _render_game_frame(profile, gold=500, lumber=0, food_text="5/10")

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=ConsoleTTSBackend(),
        enable_vlm=False,
    ) as app:
        await app.process_frame(mid_frame, elapsed_s=0.0, await_tts=True)
        await app.process_frame(mid_frame, elapsed_s=150.0, await_tts=True)
        first_sid = app.session_id
        assert first_sid is not None
        assert app.tracker.elapsed_seconds == pytest.approx(150.0)

        # Feed opening frames (StateSmoother window=3 produces smoothed opening on frames 2 & 3 -> 2 consecutive)
        await app.process_frame(opening_frame, elapsed_s=151.0, await_tts=True)
        await app.process_frame(opening_frame, elapsed_s=152.0, await_tts=True)
        await app.process_frame(opening_frame, elapsed_s=153.0, await_tts=True)

        second_sid = app.session_id
        assert second_sid is not None
        assert second_sid != first_sid
        assert app.tracker.reset_count == 1
        assert app.tracker.elapsed_seconds == pytest.approx(0.0)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT id, result, ended_at FROM sessions ORDER BY id ASC").fetchall()
        assert len(rows) == 2
        assert rows[0]["id"] == first_sid
        assert rows[0]["result"] == "ended"
        assert rows[0]["ended_at"] is not None
        assert rows[1]["id"] == second_sid
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 5. Review regression tests (clock rebase, pause->quit, capture gap, frame-1 pause, PTT, enemy_race)
# ---------------------------------------------------------------------------


async def test_coach_app_delivers_alert_immediately_after_backward_day_night_snap(
    tmp_path: Path,
) -> None:
    # Unit verify SpeechQueue.rebase_clock preserves cooldown & TTL cleanly
    sq = SpeechQueue(ttl_seconds=4.0)
    a1 = VoiceAlert(
        rule_id="r1",
        priority=AlertPriority.MACRO,
        text_en="First",
        text_zh="第一",
        created_at=250.0,
        cooldown_seconds=15.0,
    )
    assert sq.enqueue(a1, now=250.0) is True
    assert sq.pop_next(now=255.0) is None  # expired at 255s
    sq.rebase_clock(240.0)
    # 5s of 15s cooldown elapsed before snap -> still on cooldown at 240s, expires at 250s
    a1_early = a1.model_copy(update={"created_at": 240.0})
    assert sq.enqueue(a1_early, now=240.0) is False
    a1_ready = a1.model_copy(update={"created_at": 250.0})
    assert sq.enqueue(a1_ready, now=250.0) is True
    # Brand-new CRITICAL alert at 240.0 on a fresh queue after snap is immediately delivered
    sq2 = SpeechQueue(ttl_seconds=4.0)
    sq2.pop_next(now=255.0)
    sq2.rebase_clock(240.0)
    crit = VoiceAlert(
        rule_id="base_under_attack",
        priority=AlertPriority.CRITICAL,
        text_en="Base under attack!",
        text_zh="主矿遇袭！",
        created_at=240.0,
        cooldown_seconds=8.0,
    )
    assert sq2.enqueue(crit, now=240.0) is True
    assert sq2.pop_next(now=240.0) is not None

    # End-to-end CoachApp test: backward 255s -> 240s day/night snap must NOT blackout alerts!
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    tts = ConsoleTTSBackend()

    day_calm = _render_game_frame(
        profile, gold=250, lumber=100, food_text="18/30", clock_fill=(20, 200, 250)
    )
    night_alert = _render_game_frame(
        profile, gold=250, lumber=100, food_text="38/40", clock_fill=(230, 130, 30)
    )

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=tts,
        enable_vlm=False,
    ) as app:
        # Advance to t=254s in day phase (advances SpeechQueue._last_now to 254.0)
        await app.process_frame(day_calm, elapsed_s=0.0, await_tts=True)
        await app.process_frame(day_calm, elapsed_s=254.0, await_tts=True)
        # Mute a rule at 254s for 90s (until 344s); after -14s rebase it should expire at 330s
        app.reflex.mute_rule("idle_worker", until_ts=344.0)

        # 1st night frame at 254.5s (streak=1), 2nd night frame at 255.0s -> snaps 255.0 -> 240.0!
        await app.process_frame(night_alert, elapsed_s=254.5, await_tts=True)
        emitted = await app.process_frame(night_alert, elapsed_s=255.0, await_tts=True)

        assert app.tracker.elapsed_seconds == pytest.approx(240.0)
        assert app.reflex.muted_rules_until["idle_worker"] == pytest.approx(329.5)
        assert any(a.rule_id == "supply_guard" for a in emitted)
        assert any("Moon Well" in text for text, _ in tts.spoken)


async def test_manual_pause_then_quit_to_menu_releases_pause_and_triggers_off_game_reset(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    db_path = tmp_path / "pause_quit.db"
    store = SessionStore(db_path)

    in_game_frame = _render_game_frame(profile, gold=300, lumber=150, food_text="20/30")
    menu_frame = np.full((1080, 1920, 3), (12, 14, 16), dtype=np.uint8)

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=ConsoleTTSBackend(),
        pause_detector=PauseDetector(off_game_pause_grace_seconds=5.0),
        enable_vlm=False,
    ) as app:
        await app.process_frame(in_game_frame, elapsed_s=0.0, await_tts=True)
        await app.process_frame(in_game_frame, elapsed_s=30.0, await_tts=True)
        app.tracker.set_enemy_race("human")
        sid = app.session_id
        assert sid is not None

        # Player manually pauses, then quits to main menu (in_game=False)
        app.enqueue_pause_toggle()
        await app.process_frame(in_game_frame, elapsed_s=31.0, await_tts=True)
        assert app.tracker.is_paused is True

        # Feed menu frames so StateSmoother flips in_game -> False, then pass 5s grace + 10s off-game reset
        await app.process_frame(menu_frame, elapsed_s=32.0, await_tts=True)
        await app.process_frame(menu_frame, elapsed_s=33.0, await_tts=True)
        assert app.tracker.is_paused is True  # still inside 5s grace window (0s elapsed off-game)

        # Past 5s grace (33 + 5 = 38) -> pause releases; past +10s off_game_reset (48) -> match resets!
        await app.process_frame(menu_frame, elapsed_s=38.0, await_tts=True)
        assert app.tracker.is_paused is False
        assert app.tracker.match_start_ts is not None

        await app.process_frame(menu_frame, elapsed_s=48.0, await_tts=True)
        assert app.tracker.match_start_ts is None
        assert app.tracker.reset_count == 1
        assert app.session_id is None

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT result, enemy_race, ended_at FROM sessions WHERE id = ?", (sid,)).fetchone()
        assert row is not None
        assert row["result"] == "ended"
        assert row["enemy_race"] == "human"
        assert row["ended_at"] is not None
    finally:
        conn.close()


async def test_run_live_capture_gap_clears_pause_detector_baseline_without_false_pause_or_backdate(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")

    frame_a = _render_game_frame(profile, gold=300, lumber=150, food_text="20/30", viewport_fill=(25, 35, 25))
    frame_b = _render_game_frame(profile, gold=310, lumber=150, food_text="20/30", viewport_fill=(95, 95, 95))
    # Frame 0: frame_a (t=100)
    # Frame 1: frame_b (t=106 -> motion sets has_seen_activity=True, elapsed=6.0 >= 5.0)
    # Frame 2: frame_b (t=107 -> identical frame starts _frozen_since=107.0)
    # Frame 3: None    (t=107.5 -> 30s minimize gap! must clear PauseDetector baseline & _frozen_since)
    # Frame 4: frame_b (t=137.5 -> restore same scene; must NOT falsely pause or backdate by 30s!)
    source = _ListFrameSource([frame_a, frame_b, frame_b, None, frame_b])

    now_val = [100.0]
    step = [0]

    def fake_clock() -> float:
        return now_val[0]

    async def fake_sleep(_delay: float) -> None:
        step[0] += 1
        if step[0] == 1:
            now_val[0] += 6.0
        elif step[0] == 2:
            now_val[0] += 1.0
        elif step[0] == 3:
            now_val[0] += 0.5
        elif step[0] == 4:
            now_val[0] += 30.0

    app = CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=ConsoleTTSBackend(),
        enable_vlm=False,
        clock=fake_clock,
        sleep=fake_sleep,
    )

    await app.run_live(max_iterations=5, idle_poll_hz=0.5)

    assert app.pause_detector.has_seen_activity is True
    assert app.tracker.is_paused is False
    assert app.tracker.elapsed_seconds == pytest.approx(37.5)


async def test_frame_one_manual_pause_in_tracker_and_coach_app(tmp_path: Path) -> None:
    # Direct MatchTracker check
    tracker = MatchTracker(player_race="night_elf")
    s0 = tracker.update(GameState(in_game=True, gold=500, lumber=150), now=100.0, is_paused=True)
    assert s0.is_paused is True
    assert s0.elapsed_seconds == pytest.approx(0.0)
    assert tracker.match_start_ts == pytest.approx(100.0)
    assert tracker.preview_elapsed(120.0) == pytest.approx(0.0)

    s1 = tracker.update(GameState(in_game=True, gold=500, lumber=150), now=120.0, is_paused=True)
    assert s1.is_paused is True
    assert s1.elapsed_seconds == pytest.approx(0.0)

    s2 = tracker.update(GameState(in_game=True, gold=500, lumber=150), now=121.0, is_paused=False)
    assert s2.is_paused is False
    assert s2.elapsed_seconds == pytest.approx(0.0)

    s3 = tracker.update(GameState(in_game=True, gold=510, lumber=150), now=123.0, is_paused=False)
    assert s3.elapsed_seconds == pytest.approx(2.0)

    # CoachApp live-clock check on frame 1
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    frame = _render_game_frame(profile, gold=500, lumber=150, food_text="38/40")
    wall = [200.0]

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=ConsoleTTSBackend(),
        enable_vlm=False,
        clock=lambda: wall[0],
    ) as app:
        app.enqueue_pause_toggle()
        emitted = await app.process_frame(frame, await_tts=True)
        assert emitted == []
        assert app.tracker.is_paused is True
        assert app.tracker.elapsed_seconds == pytest.approx(0.0)

        wall[0] = 225.0
        await app.process_frame(frame, await_tts=True)
        assert app.tracker.is_paused is True
        assert app.tracker.elapsed_seconds == pytest.approx(0.0)


async def test_coach_app_ptt_and_f9_work_while_paused(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    tts = ConsoleTTSBackend()

    class _FakeMic:
        def start(self) -> bool:
            return True

        def stop(self) -> bytes | None:
            return b"RIFF_PAUSED_WAV"

        def close(self) -> None:
            return None

    class _FakeSTT:
        async def transcribe(self, wav_bytes: bytes, *, language: str | None = None) -> str | None:
            del wav_bytes, language
            return "What should I build next?"

        async def aclose(self) -> None:
            return None

    class _AnsweringStrategist(_CountingStrategist):
        async def advise(
            self,
            state: GameState,
            frame_bgr: np.ndarray | None = None,
            *,
            trigger_reason: str = "periodic",
            user_question: str | None = None,
            recent_weaknesses: dict[str, int] | None = None,
            now: float = 0.0,
        ) -> VoiceAlert | None:
            await super().advise(
                state,
                frame_bgr,
                trigger_reason=trigger_reason,
                user_question=user_question,
                recent_weaknesses=recent_weaknesses,
                now=now,
            )
            return VoiceAlert(
                rule_id="vlm:ptt",
                priority=AlertPriority.PTT_ANSWER,
                text_en="Add Lore and Bears.",
                text_zh="补知识古树出熊。",
                created_at=now,
                cooldown_seconds=0.0,
            )

    strategist = _AnsweringStrategist()
    frame = _render_game_frame(profile, gold=300, lumber=150, food_text="20/30")

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=tts,
        stt=_FakeSTT(),  # type: ignore[arg-type]
        mic_recorder=_FakeMic(),  # type: ignore[arg-type]
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
    ) as app:
        await app.process_frame(frame, elapsed_s=0.0, await_tts=True)
        await app.process_frame(frame, elapsed_s=40.0, await_tts=True)

        # Pause match
        app.enqueue_pause_toggle()
        await app.process_frame(frame, elapsed_s=41.0, await_tts=True)
        assert app.tracker.is_paused is True

        # PTT still works while paused
        app.enqueue_ptt_start()
        app.enqueue_ptt_stop()
        await app.process_frame(frame, elapsed_s=55.0, await_tts=True)
        await app._drain_background_tasks(drain_speech=True)
        assert len(strategist.calls) == 1
        assert strategist.calls[0]["trigger_reason"] == "ptt"
        assert ("Add Lore and Bears.", "en") in tts.spoken

        # F9 manual reset still works while paused
        app.enqueue_reset()
        await app.process_frame(frame, elapsed_s=60.0, await_tts=True)
        assert app.tracker.is_paused is False
        assert app.tracker.match_start_ts is None
        assert ("Match reset.", "en") in tts.spoken


async def test_opening_signature_500g_150l_preserves_enemy_race_and_suppresses_rollover_auto_scout(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    db_path = tmp_path / "opening_500_150.db"
    store = SessionStore(db_path)
    strategist = _CountingStrategist()

    mid_frame = _render_game_frame(profile, gold=250, lumber=220, food_text="36/50")
    melee_opening_frame = _render_game_frame(profile, gold=500, lumber=150, food_text="5/10")

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=ConsoleTTSBackend(),
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
    ) as app:
        await app.process_frame(mid_frame, elapsed_s=0.0, await_tts=True)
        await app.process_frame(mid_frame, elapsed_s=150.0, await_tts=True)
        app.tracker.set_enemy_race("undead")
        first_sid = app.session_id
        assert first_sid is not None

        # Drain any periodic VLM call triggered at 150s before testing the rollover frame
        await app._drain_background_tasks(drain_speech=False)
        calls_before_rollover = len(strategist.calls)

        # Force stale activity_classifier.classify() to request auto_scout on the rollover frame
        app.activity_classifier.classify = lambda *_a, **_kw: ActivityObservation(  # type: ignore[method-assign]
            activity=ActivityState.SCOUTING,
            motion_score=0.0,
            viewport_enemy_spotted=True,
            should_auto_scout=True,
        )

        # Feed real War3 500g / 150l opening frames (3 frames -> 2 smoothed opening frames -> rollover)
        await app.process_frame(melee_opening_frame, elapsed_s=151.0, await_tts=True)
        await app._drain_background_tasks(drain_speech=False)
        calls_before_final_rollover = len(strategist.calls)

        await app.process_frame(melee_opening_frame, elapsed_s=152.0, await_tts=True)
        await app._drain_background_tasks(drain_speech=False)
        calls_before_trigger_frame = len(strategist.calls)

        # Frame 3 triggers auto_reset: must suppress stale auto_scout on this exact rollover frame!
        await app.process_frame(melee_opening_frame, elapsed_s=153.0, await_tts=True)
        await app._drain_background_tasks(drain_speech=False)

        assert len(strategist.calls) == calls_before_trigger_frame
        assert calls_before_rollover >= 0 and calls_before_final_rollover >= 0
        assert app.tracker.reset_count == 1
        assert app.tracker.elapsed_seconds == pytest.approx(0.0)
        assert app.session_id is not None
        assert app.session_id != first_sid

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT result, enemy_race, ended_at FROM sessions WHERE id = ?",
            (first_sid,),
        ).fetchone()
        assert row is not None
        assert row["result"] == "ended"
        assert row["enemy_race"] == "undead"
        assert row["ended_at"] is not None
    finally:
        conn.close()
