from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from war3_solo_coach.app import CoachApp, run_calibrate_on_image
from war3_solo_coach.capture.base import (
    FrameSource,
    HUDProfile,
    MapCreepProfile,
    load_hud_profile,
    load_map_profile,
)
from war3_solo_coach.cli import main as cli_main
from war3_solo_coach.config import AppConfig, resolve_resource_path
from war3_solo_coach.state.models import (
    AlertPriority,
    CampStatus,
    GameState,
    OpponentPosture,
    QuickResponseEvent,
    VoiceAlert,
)
from war3_solo_coach.state.playbook import load_playbook
from war3_solo_coach.state.store import SessionStore
from war3_solo_coach.voice.tts import ConsoleTTSBackend

REPO_ROOT = Path(__file__).resolve().parent.parent

_TIER_BGR = {
    "green": (25, 225, 25),
    "orange": (15, 145, 250),
    "red": (15, 15, 235),
}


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


def _draw_bar(
    frame: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
    fill_ratio: float,
    color_bgr: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = roi_bounds
    frame[y1:y2, x1:x2] = (10, 10, 10)
    width = x2 - x1
    filled_w = int(round(width * fill_ratio))
    if filled_w > 0:
        frame[y1 + 1 : max(y1 + 2, y2 - 1), x1 : x1 + filled_w] = color_bgr


def _draw_camera_trapezoid(
    minimap: np.ndarray,
    cx: float,
    cy: float,
    box_w: int = 34,
    box_h: int = 24,
) -> None:
    h, w = minimap.shape[:2]
    px = int(round(cx * w))
    py = int(round(cy * h))
    pts = np.array(
        [
            [px - box_w // 2, py - box_h // 2],
            [px + box_w // 2, py - box_h // 2],
            [px + box_w // 2 - 4, py + box_h // 2],
            [px - box_w // 2 + 4, py + box_h // 2],
        ],
        dtype=np.int32,
    )
    cv2.polylines(minimap, [pts], isClosed=True, color=(255, 255, 255), thickness=2)


def _render_game_frame(
    profile: HUDProfile,
    map_profile: MapCreepProfile | None = None,
    *,
    gold: int = 350,
    lumber: int = 120,
    food_text: str = "12/20",
    hero1_hp: float = 1.0,
    hero1_mp: float = 0.65,
    idle_worker: bool = False,
    camera_xy: tuple[float, float] = (0.10, 0.10),
    cleared_camps: set[str] | None = None,
    viewport_mode: str = "quiet",
    viewport_bg: tuple[int, int, int] = (30, 40, 30),
) -> np.ndarray:
    cleared = cleared_camps or set()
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

    hp_color = (20, 20, 230) if hero1_hp < 0.30 else (20, 220, 20)
    _draw_bar(frame, profile.rois["hero_1_hp"].to_pixels(1920, 1080), hero1_hp, hp_color)
    _draw_bar(frame, profile.rois["hero_1_mp"].to_pixels(1920, 1080), hero1_mp, (235, 110, 20))

    if idle_worker:
        ix1, iy1, ix2, iy2 = profile.rois["idle_worker"].to_pixels(1920, 1080)
        frame[iy1 + 8 : iy2 - 8, ix1 + 8 : ix2 - 8] = (20, 200, 240)

    mx1, my1, mx2, my2 = profile.rois["minimap"].to_pixels(1920, 1080)
    minimap = np.full((my2 - my1, mx2 - mx1, 3), (20, 30, 22), dtype=np.uint8)
    mh, mw = minimap.shape[:2]
    if map_profile is not None:
        for camp in map_profile.camps:
            if camp.camp_id in cleared:
                continue
            cx = int(round(camp.x * mw))
            cy = int(round(camp.y * mh))
            cv2.circle(minimap, (cx, cy), 4, _TIER_BGR[camp.tier], -1)
    _draw_camera_trapezoid(minimap, camera_xy[0], camera_xy[1])
    frame[my1:my2, mx1:mx2] = minimap

    vx1, vy1, vx2, vy2 = profile.rois["viewport"].to_pixels(1920, 1080)
    viewport = np.full((vy2 - vy1, vx2 - vx1, 3), viewport_bg, dtype=np.uint8)
    if viewport_mode == "creeping":
        viewport[100:220, 200:380] = (20, 220, 20)
        viewport[260:380, 520:700] = (15, 190, 245)
    elif viewport_mode == "battle":
        viewport[80:220, 160:360] = (10, 10, 240)
        viewport[280:420, 620:820] = (20, 220, 20)
    frame[vy1:vy2, vx1:vx2] = viewport

    return frame


class _ListFrameSource(FrameSource):
    """Deterministic FrameSource yielding frames (or None) from a predefined sequence."""

    def __init__(
        self,
        frames: list[np.ndarray | None],
        *,
        on_grab: Any = None,
    ) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._on_grab = on_grab
        self.closed = False

    def grab(self) -> np.ndarray | None:
        if self._idx >= len(self._frames):
            return None
        idx = self._idx
        frame = self._frames[idx]
        self._idx += 1
        if self._on_grab is not None:
            self._on_grab(idx)
        return frame

    def close(self) -> None:
        self.closed = True


class _FakeStrategist:
    """Mocked StrategistClient supporting scripted turns, blocking gates, and lifecycle tracking."""

    def __init__(
        self,
        responses: list[dict[str, Any]] | None = None,
        *,
        gate: asyncio.Event | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._gate = gate
        self.calls: list[dict[str, Any]] = []
        self.detected_enemy_race: str | None = None
        self.detected_posture: OpponentPosture | None = None
        self.memory_notes: list[str] = []
        self.closed = False
        self.started_event = asyncio.Event()

    def add_memory_note(self, note: str) -> None:
        self.memory_notes.append(note)

    def reset(self) -> None:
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
                "has_frame": frame_bgr is not None,
                "recent_weaknesses": dict(recent_weaknesses or {}),
                "now": now,
            }
        )
        self.started_event.set()
        if self._gate is not None:
            await self._gate.wait()

        if not self._responses:
            return None
        spec = self._responses.pop(0)
        if spec.get("enemy_race") is not None:
            self.detected_enemy_race = spec["enemy_race"]
        if spec.get("opponent_posture") is not None:
            self.detected_posture = spec["opponent_posture"]
        if spec.get("memory_note"):
            self.memory_notes.append(spec["memory_note"])
        return spec.get("alert")

    async def aclose(self) -> None:
        self.closed = True


class _FakeMicRecorder:
    def __init__(self, wav_bytes: bytes = b"RIFFfakewavdata") -> None:
        self._wav = wav_bytes
        self.started_count = 0
        self.stopped_count = 0
        self.closed = False

    def start(self) -> bool:
        self.started_count += 1
        return True

    def stop(self) -> bytes | None:
        self.stopped_count += 1
        return self._wav

    def close(self) -> None:
        self.closed = True


class _FakeSTTClient:
    def __init__(self, transcript: str = "Should I expand now?") -> None:
        self.transcript = transcript
        self.calls: list[tuple[bytes, str | None]] = []
        self.closed = False

    async def transcribe(self, wav_bytes: bytes, *, language: str | None = None) -> str | None:
        self.calls.append((wav_bytes, language))
        return self.transcript

    async def aclose(self) -> None:
        self.closed = True


class _FakeHotkeyListener:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


def _make_base_config(tmp_path: Path, *, race: str = "night_elf", language: str = "en") -> AppConfig:
    return AppConfig(
        language=language,
        race=race,
        profile=str(REPO_ROOT / "profiles/classic_16x9.yaml"),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        log_dir=str(tmp_path / "logs"),
        db_path=str(tmp_path / "coach.db"),
        knowledge_path=str(REPO_ROOT / "knowledge/war3-solo-coach.md"),
        map_profile=str(REPO_ROOT / "maps/last_refuge.yaml"),
    )


# ---------------------------------------------------------------------------
# 1. CoachApp.run_until_eof end-to-end (Tier 1 + VLM + QR + SQLite persistence)
# ---------------------------------------------------------------------------


async def test_coach_app_run_until_eof_full_pipeline_and_sqlite_persistence(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    map_profile = load_map_profile(REPO_ROOT / "maps/last_refuge.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")

    # Build a synthetic frame sequence:
    # 0-2: 38/40 food -> triggers Tier 1 supply_guard (3 frames for StateSmoother window=3)
    # 3:   QR_D dismisses supply_guard
    # 4:   QR_A triggers quick_scout VLM -> returns Orc + FAST_TECH + is_question=True
    # 5:   QR_5 answers the open VLM question
    # 6-8: MF_CREEPING with natural_shop_green cleared -> CLEARED_BY_ME persisted
    frames: list[np.ndarray] = [
        _render_game_frame(profile, map_profile, gold=300, lumber=140, food_text="38/40", hero1_hp=0.95, camera_xy=(0.10, 0.90)),
        _render_game_frame(profile, map_profile, gold=305, lumber=145, food_text="38/40", hero1_hp=0.95, camera_xy=(0.10, 0.90)),
        _render_game_frame(profile, map_profile, gold=310, lumber=150, food_text="38/40", hero1_hp=0.95, camera_xy=(0.10, 0.90)),
        _render_game_frame(profile, map_profile, gold=315, lumber=155, food_text="38/40", hero1_hp=0.95, camera_xy=(0.10, 0.90)),
        _render_game_frame(profile, map_profile, gold=320, lumber=160, food_text="38/40", hero1_hp=0.92, camera_xy=(0.10, 0.90)),
        _render_game_frame(profile, map_profile, gold=325, lumber=165, food_text="38/40", hero1_hp=0.90, camera_xy=(0.10, 0.90)),
        _render_game_frame(
            profile,
            map_profile,
            gold=330,
            lumber=170,
            food_text="38/40",
            hero1_hp=0.82,
            camera_xy=(0.30, 0.70),
            cleared_camps={"natural_shop_green"},
            viewport_mode="creeping",
        ),
        _render_game_frame(
            profile,
            map_profile,
            gold=335,
            lumber=175,
            food_text="38/40",
            hero1_hp=0.80,
            camera_xy=(0.30, 0.70),
            cleared_camps={"natural_shop_green"},
            viewport_mode="creeping",
        ),
        _render_game_frame(
            profile,
            map_profile,
            gold=340,
            lumber=180,
            food_text="38/40",
            hero1_hp=0.78,
            camera_xy=(0.30, 0.70),
            cleared_camps={"natural_shop_green"},
            viewport_mode="creeping",
        ),
    ]

    strategist = _FakeStrategist(
        responses=[
            {
                "enemy_race": "orc",
                "opponent_posture": OpponentPosture.FAST_TECH,
                "memory_note": "Orc fast tech spotted on scout",
                "alert": VoiceAlert(
                    rule_id="vlm:quick_scout",
                    priority=AlertPriority.MACRO,
                    text_en="Orc fast tech — is he skipping Barracks? Double-tap 5 yes.",
                    text_zh="兽族速科，确认跳过兵营？双击5确认。",
                    created_at=0.0,
                    cooldown_seconds=0.0,
                    is_question=True,
                    question_id="vlm_q_1",
                    default_assumption="fast_tech",
                ),
            }
        ]
    )
    tts = ConsoleTTSBackend()
    db_path = tmp_path / "e2e_coach.db"
    store = SessionStore(db_path)

    app_holder: list[CoachApp] = []

    def _on_grab(idx: int) -> None:
        app = app_holder[0]
        if idx == 3:
            # Dismiss the supply_guard alert spoken on frame 2
            app.enqueue_quick_response(
                QuickResponseEvent(
                    signal_id="QR_D",
                    key="d",
                    mode="idle",
                    semantic_action="dismiss_mute",
                    match_elapsed_s=1.5,
                    triggered_at_ms=1500.0,
                )
            )
        elif idx == 4:
            # Trigger quick_scout VLM
            app.enqueue_quick_response(
                QuickResponseEvent(
                    signal_id="QR_A",
                    key="a",
                    mode="idle",
                    semantic_action="scout_snapshot",
                    match_elapsed_s=2.0,
                    triggered_at_ms=2000.0,
                )
            )
        elif idx == 6:
            # By frame 6, VLM task from frame 4 has finished and opened question window
            app.enqueue_quick_response(
                QuickResponseEvent(
                    signal_id="QR_5",
                    key="5",
                    mode="awaiting_answer",
                    semantic_action="answer_a_yes",
                    question_id="vlm_q_1",
                    match_elapsed_s=3.0,
                    triggered_at_ms=3000.0,
                )
            )

    source = _ListFrameSource(frames, on_grab=_on_grab)

    async with CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        map_profile=map_profile,
        playbook=playbook,
        store=store,
        tts=tts,
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
        enable_hotkeys=False,
    ) as app:
        app_holder.append(app)
        summary = await app.run_until_eof(step_seconds=0.5, drain_background=True)

        # Verify MatchTracker synced VLM enemy_race & opponent_posture
        assert app.tracker.enemy_race == "orc"
        assert app.tracker.opponent_posture == OpponentPosture.FAST_TECH
        # Verify VLM opened the question window
        assert app.hotkey_bridge.active_question_id == "vlm_q_1"

    assert summary["frames_processed"] == len(frames)
    assert summary["quick_responses"] == 3
    assert summary["vlm_calls"] == 1
    assert summary["match_id"] is not None
    assert source.closed is True
    assert strategist.closed is True

    spoken_texts = [text for text, _ in tts.spoken]
    assert any("Moon Well" in t for t in spoken_texts)  # Tier 1 supply_guard
    assert "Muted." in spoken_texts  # QR_D ack
    assert "Scouting." in spoken_texts  # QR_A ack
    assert "Got it." in spoken_texts  # QR_5 answer ack
    assert any("Orc fast tech" in t for t in spoken_texts)  # VLM alert

    # Verify strategist received quick_scout trigger and memory note from QR_5
    assert len(strategist.calls) == 1
    assert strategist.calls[0]["trigger_reason"] == "quick_scout"
    assert any("answer_a_yes" in n for n in strategist.memory_notes)

    # Direct SQLite persistence audit
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        sess = conn.execute(
            "SELECT player_race, enemy_race, map_name, result, ended_at FROM sessions WHERE id = ?",
            (summary["match_id"],),
        ).fetchone()
        assert sess is not None
        assert sess["player_race"] == "night_elf"
        assert sess["enemy_race"] == "orc"
        assert sess["map_name"] == map_profile.map_name
        assert sess["result"] == "completed"
        assert sess["ended_at"] is not None

        # Verify dismissed flag on supply_guard after QR_D
        dismissed_row = conn.execute(
            "SELECT rule_id, dismissed FROM alerts WHERE session_id = ? AND rule_id = 'supply_guard'",
            (summary["match_id"],),
        ).fetchone()
        assert dismissed_row is not None
        assert dismissed_row["dismissed"] == 1

        # Verify match_events recorded quick_response, vlm_advise, camp_cleared, alert_spoken
        event_types = {
            row["event_type"]
            for row in conn.execute(
                "SELECT event_type FROM match_events WHERE session_id = ?",
                (summary["match_id"],),
            ).fetchall()
        }
        assert {"quick_response", "vlm_advise", "camp_cleared", "alert_spoken"}.issubset(event_types)

        # Verify cleared creep camp persisted in camp_states
        camp_row = conn.execute(
            "SELECT camp_id, status FROM camp_states WHERE session_id = ? AND camp_id = 'natural_shop_green'",
            (summary["match_id"],),
        ).fetchone()
        assert camp_row is not None
        assert camp_row["status"] == CampStatus.CLEARED_BY_ME.value
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. CoachApp PTT flow (ptt_start -> ptt_stop -> MicRecorder -> STT -> VLM -> TTS)
# ---------------------------------------------------------------------------


async def test_coach_app_ptt_flow(tmp_path: Path) -> None:
    cfg = _make_base_config(tmp_path, race="undead", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/undead.yaml")

    frames = [
        _render_game_frame(profile, gold=250, lumber=100, food_text="20/30"),
        _render_game_frame(profile, gold=260, lumber=110, food_text="20/30"),
        _render_game_frame(profile, gold=270, lumber=120, food_text="20/30"),
    ]

    mic = _FakeMicRecorder(wav_bytes=b"RIFF_TEST_WAV_BYTES")
    stt = _FakeSTTClient(transcript="Should I expand or tech to Tier 3?")
    strategist = _FakeStrategist(
        responses=[
            {
                "enemy_race": "human",
                "opponent_posture": OpponentPosture.FAST_EXPAND,
                "alert": VoiceAlert(
                    rule_id="vlm:ptt",
                    priority=AlertPriority.PTT_ANSWER,
                    text_en="Push his natural with Fiends and Lich timing.",
                    text_zh="蜘蛛巫妖强势期直接压制分矿。",
                    created_at=0.0,
                    cooldown_seconds=0.0,
                ),
            }
        ]
    )
    tts = ConsoleTTSBackend()
    db_path = tmp_path / "ptt_coach.db"
    store = SessionStore(db_path)

    app_holder: list[CoachApp] = []

    def _on_grab(idx: int) -> None:
        app = app_holder[0]
        if idx == 1:
            app.enqueue_ptt_start()
        elif idx == 2:
            app.enqueue_ptt_stop()

    source = _ListFrameSource(frames, on_grab=_on_grab)

    async with CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=tts,
        stt=stt,  # type: ignore[arg-type]
        mic_recorder=mic,  # type: ignore[arg-type]
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
    ) as app:
        app_holder.append(app)
        summary = await app.run_until_eof(step_seconds=0.5, drain_background=True)

    assert mic.started_count == 1
    assert mic.stopped_count == 1
    assert mic.closed is True
    assert stt.closed is True
    assert len(stt.calls) == 1
    assert stt.calls[0] == (b"RIFF_TEST_WAV_BYTES", "en")

    assert len(strategist.calls) == 1
    assert strategist.calls[0]["trigger_reason"] == "ptt"
    assert strategist.calls[0]["user_question"] == "Should I expand or tech to Tier 3?"

    assert any("Push his natural" in text for text, _ in tts.spoken)
    assert summary["vlm_calls"] == 1

    conn = sqlite3.connect(str(db_path))
    try:
        events = [
            (r[0], json.loads(r[1]))
            for r in conn.execute(
                "SELECT event_type, payload_json FROM match_events WHERE session_id = ? ORDER BY id ASC",
                (summary["match_id"],),
            ).fetchall()
        ]
        types = [et for et, _ in events]
        assert "ptt_start" in types
        assert "ptt_stop" in types
        assert "ptt_transcript" in types
        transcript_payload = next(p for et, p in events if et == "ptt_transcript")
        assert transcript_payload["transcript"] == "Should I expand or tech to Tier 3?"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. CoachApp.run_live: idle throttling, active processing, stop_event, aclose()
# ---------------------------------------------------------------------------


async def test_coach_app_run_live_idle_throttling_stop_event_and_idempotent_aclose(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path, race="undead", language="en")
    cfg = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"fps": 2.0})})
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/undead.yaml")

    active_frame = _render_game_frame(profile, gold=250, lumber=100, food_text="12/20")
    # Sequence: idle (None), idle (None), active frame, active frame, then stop_event fires
    source = _ListFrameSource([None, None, active_frame, active_frame, active_frame])

    now_val = [100.0]
    sleep_delays: list[float] = []
    stop_event = asyncio.Event()

    def fake_clock() -> float:
        return now_val[0]

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        now_val[0] += delay
        if len(sleep_delays) >= 4:
            stop_event.set()

    listener = _FakeHotkeyListener()
    mic = _FakeMicRecorder()
    tts = ConsoleTTSBackend()
    store = SessionStore(":memory:")

    app = CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=tts,
        mic_recorder=mic,  # type: ignore[arg-type]
        hotkey_listener=listener,  # type: ignore[arg-type]
        enable_hotkeys=True,
        enable_vlm=False,
        clock=fake_clock,
        sleep=fake_sleep,
    )

    summary = await app.run_live(stop_event=stop_event, idle_poll_hz=0.5)

    assert listener.started is True
    assert listener.stopped is True
    assert source.closed is True
    assert mic.closed is True
    assert summary["frames_processed"] == 2
    # First 2 grabs returned None -> idle interval (1 / 0.5 = 2.0s)
    # Next 2 grabs returned frames -> active interval (1 / 2.0 = 0.5s)
    assert sleep_delays == [pytest.approx(2.0), pytest.approx(2.0), pytest.approx(0.5), pytest.approx(0.5)]

    # Calling aclose() again must be idempotent and safe
    await app.aclose()
    await app.aclose()


# ---------------------------------------------------------------------------
# 4. Non-blocking VLM verification
# ---------------------------------------------------------------------------


async def test_coach_app_non_blocking_vlm_does_not_stall_process_frame(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path, race="undead", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/undead.yaml")

    gate = asyncio.Event()
    strategist = _FakeStrategist(
        responses=[
            {
                "enemy_race": "human",
                "opponent_posture": OpponentPosture.EARLY_PRESSURE,
                "alert": VoiceAlert(
                    rule_id="vlm:quick_scout",
                    priority=AlertPriority.MACRO,
                    text_en="Tower rush incoming — build Nerubian Tower.",
                    text_zh="人族速塔压制，补冰塔防守。",
                    created_at=0.0,
                    cooldown_seconds=0.0,
                ),
            }
        ],
        gate=gate,
    )
    tts = ConsoleTTSBackend()
    frame = _render_game_frame(profile, gold=250, lumber=100, food_text="18/30")

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=tts,
        strategist=strategist,  # type: ignore[arg-type]
        enable_vlm=True,
    ) as app:
        # Warm up match state
        await app.process_frame(frame, elapsed_s=0.0, await_tts=True)

        # Trigger quick_scout on tick 1 -> launches background VLM task blocked on `gate`
        app.enqueue_quick_response(
            QuickResponseEvent(
                signal_id="QR_A",
                key="a",
                mode="idle",
                semantic_action="scout_snapshot",
                match_elapsed_s=1.0,
                triggered_at_ms=1000.0,
            )
        )
        await asyncio.wait_for(app.process_frame(frame, elapsed_s=1.0, await_tts=True), timeout=2.0)

        # Wait for background VLM coroutine to enter advise() and block on `gate`
        await asyncio.wait_for(strategist.started_event.wait(), timeout=2.0)
        assert app._is_vlm_in_flight() is True

        # Queue another manual scout while VLM is still blocked -> must NOT stall AND must NOT double-call
        app.enqueue_scout()
        await asyncio.wait_for(app.process_frame(frame, elapsed_s=1.5, await_tts=True), timeout=2.0)
        await asyncio.wait_for(app.process_frame(frame, elapsed_s=2.0, await_tts=True), timeout=2.0)

        assert len(strategist.calls) == 1
        assert app.summary.frames_processed == 4

        # Release the VLM gate and drain background tasks -> alert should now be spoken
        gate.set()
        await app._drain_background_tasks(drain_speech=True)

        assert app.tracker.enemy_race == "human"
        assert app.tracker.opponent_posture == OpponentPosture.EARLY_PRESSURE
        assert any("Tower rush incoming" in text for text, _ in tts.spoken)


# ---------------------------------------------------------------------------
# 5. run_calibrate_on_image (including non-ASCII paths) & resolve_resource_path
# ---------------------------------------------------------------------------


def test_run_calibrate_on_image_supports_non_ascii_paths(tmp_path: Path) -> None:
    profile_path = REPO_ROOT / "profiles/classic_16x9.yaml"
    profile = load_hud_profile(profile_path)

    in_dir = tmp_path / "校准输入_测试"
    out_dir = tmp_path / "校准输出_预览"
    in_dir.mkdir(parents=True)
    img_path = in_dir / "魔兽截图.png"
    out_path = out_dir / "框选结果.png"

    base_frame = _render_game_frame(profile, gold=500, lumber=200, food_text="24/30")
    ok, encoded = cv2.imencode(".png", base_frame)
    assert ok
    img_path.write_bytes(encoded.tobytes())

    saved = run_calibrate_on_image(img_path, profile_path, out_path)
    assert saved == out_path
    assert out_path.is_file()

    decoded = cv2.imdecode(np.frombuffer(out_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == base_frame.shape
    # Drawing ROI overlays must visibly modify the image pixels
    assert not np.array_equal(decoded, base_frame)


def test_run_calibrate_on_image_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_calibrate_on_image(
            tmp_path / "does_not_exist.png",
            REPO_ROOT / "profiles/classic_16x9.yaml",
            tmp_path / "out.png",
        )


def test_resolve_resource_path_precedence_and_meipass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Absolute path returned as-is
    abs_target = tmp_path / "abs.yaml"
    assert resolve_resource_path(abs_target) == abs_target

    # 2. base_dir fallback when CWD does not have it
    base_dir = tmp_path / "workspace"
    (base_dir / "profiles").mkdir(parents=True)
    base_file = base_dir / "profiles/custom_only_in_base.yaml"
    base_file.write_text("name: test\n", encoding="utf-8")
    assert resolve_resource_path("profiles/custom_only_in_base.yaml", base_dir=base_dir) == base_file

    # 3. PyInstaller sys._MEIPASS fallback when not in CWD or base_dir
    bundle_dir = tmp_path / "meipass_bundle"
    (bundle_dir / "profiles").mkdir(parents=True)
    bundle_file = bundle_dir / "profiles/bundled_only.yaml"
    bundle_file.write_text("name: bundled\n", encoding="utf-8")
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    assert resolve_resource_path("profiles/bundled_only.yaml", base_dir=base_dir) == bundle_file


# ---------------------------------------------------------------------------
# 6. CLI tests (calibrate, replay, cache-voices, analyze-replays, error codes)
# ---------------------------------------------------------------------------


def _write_test_config(tmp_path: Path) -> Path:
    cfg_data = {
        "language": "en",
        "race": "night_elf",
        "profile": str(REPO_ROOT / "profiles/classic_16x9.yaml"),
        "playbook_dir": str(REPO_ROOT / "playbooks"),
        "log_dir": str(tmp_path / "logs"),
        "db_path": str(tmp_path / "cli_coach.db"),
        "knowledge_path": str(REPO_ROOT / "knowledge/war3-solo-coach.md"),
        "capture": {"fps": 2.0},
        "vlm": {"enabled": False},
        "speech": {"tts_engine": "console", "cache_dir": str(tmp_path / "voice_cache")},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return cfg_path


def test_cli_calibrate_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    img_path = tmp_path / "shot.png"
    out_path = tmp_path / "preview.png"
    ok, enc = cv2.imencode(".png", _render_game_frame(profile))
    assert ok
    img_path.write_bytes(enc.tobytes())

    rc = cli_main(
        [
            "calibrate",
            "--image",
            str(img_path),
            "--profile",
            str(REPO_ROOT / "profiles/classic_16x9.yaml"),
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    assert "Calibration preview saved" in capsys.readouterr().out


def test_cli_replay_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = _write_test_config(tmp_path)
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    frame_dir = tmp_path / "replay_frames"
    frame_dir.mkdir()

    for i in range(4):
        frame = _render_game_frame(profile, gold=300 + i * 10, lumber=150, food_text="38/40")
        ok, enc = cv2.imencode(".png", frame)
        assert ok
        (frame_dir / f"f_{i:03d}.png").write_bytes(enc.tobytes())

    rc = cli_main(
        [
            "replay",
            str(frame_dir),
            "--config",
            str(cfg_path),
            "--no-vlm",
            "--tts",
            "console",
            "--fps",
            "2.0",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Replay complete: frames=4" in out
    assert (tmp_path / "cli_coach.db").is_file()


def test_cli_cache_voices_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = _write_test_config(tmp_path)

    rc = cli_main(
        [
            "cache-voices",
            "--config",
            str(cfg_path),
            "--tts",
            "console",
            "--race",
            "undead",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Voice cache ready for undead (en)" in out

    rc_all = cli_main(
        [
            "cache-voices",
            "--config",
            str(cfg_path),
            "--tts",
            "console",
            "--all-languages",
        ]
    )
    assert rc_all == 0
    out_all = capsys.readouterr().out
    assert "Voice cache ready for night_elf (all languages)" in out_all


def test_cli_analyze_replays_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty_dir = tmp_path / "replays"
    empty_dir.mkdir()
    report_path = tmp_path / "out_report.md"
    draft_path = tmp_path / "out_draft.yaml"

    rc = cli_main(
        [
            "analyze-replays",
            str(empty_dir),
            "--race",
            "undead",
            "--report",
            str(report_path),
            "--draft",
            str(draft_path),
        ]
    )
    assert rc == 0
    assert report_path.is_file()
    assert draft_path.is_file()
    assert "Analyzed 0/0 replays for undead" in capsys.readouterr().out


def test_cli_error_exit_codes_on_missing_inputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = _write_test_config(tmp_path)
    missing = tmp_path / "does_not_exist"

    assert cli_main(["run", "--config", str(missing)]) == 1
    assert cli_main(["replay", str(missing), "--config", str(cfg_path)]) == 1
    assert cli_main(["replay", str(tmp_path), "--config", str(missing)]) == 1
    assert cli_main(["replay", str(tmp_path), "--config", str(cfg_path), "--fps", "-1"]) == 1
    assert cli_main(["calibrate", "--image", str(missing), "--profile", str(REPO_ROOT / "profiles/classic_16x9.yaml")]) == 1
    assert cli_main(["calibrate", "--image", str(missing), "--profile", str(missing)]) == 1
    assert cli_main(["cache-voices", "--config", str(missing)]) == 1
    assert cli_main(["analyze-replays", str(missing)]) == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 7. Code-review regression tests (cancellation, idle PTT stop, mid-TTS QR_D, CLI edge cases)
# ---------------------------------------------------------------------------


async def test_coach_app_run_live_cancellation_propagates_and_runs_aclose(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path, race="undead", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/undead.yaml")

    source = _ListFrameSource([None] * 10)
    listener = _FakeHotkeyListener()
    mic = _FakeMicRecorder()
    entered_sleep = asyncio.Event()

    async def blocking_sleep(_delay: float) -> None:
        entered_sleep.set()
        await asyncio.Future()  # waits until task is cancelled

    app = CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=ConsoleTTSBackend(),
        mic_recorder=mic,  # type: ignore[arg-type]
        hotkey_listener=listener,  # type: ignore[arg-type]
        enable_hotkeys=True,
        enable_vlm=False,
        sleep=blocking_sleep,
    )

    task = asyncio.create_task(app.run_live(idle_poll_hz=0.5))
    await asyncio.wait_for(entered_sleep.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert app._closed is True
    assert source.closed is True
    assert mic.closed is True
    assert listener.stopped is True


async def test_coach_app_run_live_idle_drains_hotkeys_and_stops_mic_on_ptt_stop(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path, race="undead", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/undead.yaml")

    mic = _FakeMicRecorder()
    source = _ListFrameSource([None, None])
    poll_calls: list[float] = []

    async def noop_sleep(_delay: float) -> None:
        return None

    app = CoachApp(
        cfg,
        frame_source=source,
        hud_profile=profile,
        playbook=playbook,
        store=SessionStore(":memory:"),
        tts=ConsoleTTSBackend(),
        mic_recorder=mic,  # type: ignore[arg-type]
        enable_hotkeys=False,
        enable_vlm=False,
        clock=lambda: 12.5,
        sleep=noop_sleep,
    )

    orig_poll = app.hotkey_bridge.poll

    def tracked_poll(*, now_ms: float | None = None) -> None:
        if now_ms is not None:
            poll_calls.append(now_ms)
        orig_poll(now_ms=now_ms)

    app.hotkey_bridge.poll = tracked_poll  # type: ignore[method-assign]

    # Queue a stale scout event and a ptt_stop while War3 is unfocused (frame is None)
    app.enqueue_scout()
    app.enqueue_ptt_stop()

    await app.run_live(max_iterations=1, idle_poll_hz=0.5)

    assert len(poll_calls) == 1
    assert poll_calls[0] == pytest.approx(12_500.0)
    assert mic.stopped_count == 1
    assert app._hotkey_queue.empty() is True


async def test_coach_app_qr_d_mid_playback_dismisses_currently_speaking_alert(
    tmp_path: Path,
) -> None:
    cfg = _make_base_config(tmp_path, race="night_elf", language="en")
    profile = load_hud_profile(REPO_ROOT / "profiles/classic_16x9.yaml")
    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")

    speak_started = asyncio.Event()
    speak_release = asyncio.Event()

    class _BlockingTTS:
        def __init__(self) -> None:
            self.spoken: list[tuple[str, str]] = []

        async def speak(self, text: str, lang: str = "en", *, cacheable: bool = False) -> None:
            del cacheable
            if "Moon Well" in text:
                speak_started.set()
                await speak_release.wait()
            self.spoken.append((text, lang))

        async def pre_cache(self, phrases: list[tuple[str, str]]) -> int:
            del phrases
            return 0

        def close(self) -> None:
            return None

    tts = _BlockingTTS()
    db_path = tmp_path / "mid_playback_qr_d.db"
    store = SessionStore(db_path)
    frame = _render_game_frame(profile, gold=300, lumber=140, food_text="38/40", hero1_hp=0.95)

    async with CoachApp(
        cfg,
        hud_profile=profile,
        playbook=playbook,
        store=store,
        tts=tts,  # type: ignore[arg-type]
        enable_vlm=False,
    ) as app:
        # 3 frames with await_tts=False so supply_guard starts playing in background _tts_task
        await app.process_frame(frame, elapsed_s=0.0, await_tts=False)
        await app.process_frame(frame, elapsed_s=0.5, await_tts=False)
        await app.process_frame(frame, elapsed_s=1.0, await_tts=False)

        await asyncio.wait_for(speak_started.wait(), timeout=2.0)

        # Mid-playback: player double-taps 'd' (QR_D) while supply_guard is still speaking
        app.enqueue_quick_response(
            QuickResponseEvent(
                signal_id="QR_D",
                key="d",
                mode="idle",
                semantic_action="dismiss_mute",
                match_elapsed_s=1.5,
                triggered_at_ms=1500.0,
            )
        )
        await app.process_frame(frame, elapsed_s=1.5, await_tts=False)

        # Verify supply_guard is immediately muted in ReflexEngine
        assert app._last_dismissable_rule_id == "supply_guard"
        assert app.reflex._is_muted("supply_guard", 1.5) is True

        # Finish playback and drain tasks
        speak_release.set()
        await app._drain_background_tasks(drain_speech=True)
        sid = app.session_id

    assert sid is not None
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT rule_id, dismissed FROM alerts WHERE session_id = ? AND rule_id = 'supply_guard'",
            (sid,),
        ).fetchone()
        assert row is not None
        assert row["dismissed"] == 1
    finally:
        conn.close()


def test_cli_invalid_yaml_config_returns_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_cfg = tmp_path / "broken.yaml"
    bad_cfg.write_text("language: [unclosed\n  race: undead\n", encoding="utf-8")

    rc = cli_main(["cache-voices", "--config", str(bad_cfg)])
    assert rc == 1
    assert "failed to load config" in capsys.readouterr().err


def test_cli_calibrate_live_capture_none_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _EmptyLiveSource:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> _EmptyLiveSource:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def grab(self) -> None:
            return None

    monkeypatch.setattr("war3_solo_coach.cli.WindowsScreenFrameSource", _EmptyLiveSource)

    rc = cli_main(
        [
            "calibrate",
            "--profile",
            str(REPO_ROOT / "profiles/classic_16x9.yaml"),
            "--output",
            str(tmp_path / "never_created.png"),
        ]
    )
    assert rc == 1
    assert "could not capture a live Warcraft III window frame" in capsys.readouterr().err
