from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from war3_solo_coach.brain.reflex import ReflexEngine
from war3_solo_coach.capture import (
    HUDProfile,
    ImageDirFrameSource,
    MapCreepProfile,
    load_hud_profile,
    load_map_profile,
)
from war3_solo_coach.config import load_config
from war3_solo_coach.perception import (
    ActivityClassifier,
    HUDParser,
    MinimapWatcher,
    StateSmoother,
)
from war3_solo_coach.state.models import (
    ActivityState,
    AlertPriority,
    CampStatus,
    GameState,
    OpponentPosture,
)
from war3_solo_coach.state.playbook import load_playbook
from war3_solo_coach.state.store import SessionStore
from war3_solo_coach.state.tracker import MatchTracker
from war3_solo_coach.voice import QuickResponseController, apply_quick_response

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
    map_profile: MapCreepProfile,
    *,
    gold: int,
    lumber: int,
    food_text: str,
    hero1_hp: float,
    hero1_mp: float = 0.65,
    idle_worker: bool = False,
    camera_xy: tuple[float, float] = (0.10, 0.10),
    cleared_camps: set[str] | None = None,
    viewport_mode: str = "quiet",
    viewport_bg: tuple[int, int, int] = (30, 40, 30),
) -> np.ndarray:
    cleared = cleared_camps or set()
    frame = np.full((1080, 1920, 3), (12, 14, 16), dtype=np.uint8)

    # HUD resource bar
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

    # Hero 1 bars
    hp_color = (20, 20, 230) if hero1_hp < 0.30 else (20, 220, 20)
    _draw_bar(frame, profile.rois["hero_1_hp"].to_pixels(1920, 1080), hero1_hp, hp_color)
    _draw_bar(frame, profile.rois["hero_1_mp"].to_pixels(1920, 1080), hero1_mp, (235, 110, 20))

    # Idle worker badge
    if idle_worker:
        ix1, iy1, ix2, iy2 = profile.rois["idle_worker"].to_pixels(1920, 1080)
        frame[iy1 + 8 : iy2 - 8, ix1 + 8 : ix2 - 8] = (20, 200, 240)

    # Minimap with LastRefuge creep camp dots & camera trapezoid
    mx1, my1, mx2, my2 = profile.rois["minimap"].to_pixels(1920, 1080)
    minimap = np.full((my2 - my1, mx2 - mx1, 3), (20, 30, 22), dtype=np.uint8)
    mh, mw = minimap.shape[:2]
    for camp in map_profile.camps:
        if camp.camp_id in cleared:
            continue
        cx = int(round(camp.x * mw))
        cy = int(round(camp.y * mh))
        cv2.circle(minimap, (cx, cy), 4, _TIER_BGR[camp.tier], -1)
    _draw_camera_trapezoid(minimap, camera_xy[0], camera_xy[1])
    frame[my1:my2, mx1:mx2] = minimap

    # 3D battlefield viewport
    vx1, vy1, vx2, vy2 = profile.rois["viewport"].to_pixels(1920, 1080)
    viewport = np.full((vy2 - vy1, vx2 - vx1, 3), viewport_bg, dtype=np.uint8)
    if viewport_mode == "creeping":
        viewport[100:220, 200:380] = (20, 220, 20)    # Friendly green
        viewport[260:380, 520:700] = (15, 190, 245)   # Creep orange/yellow
    elif viewport_mode == "battle":
        viewport[80:220, 160:360] = (10, 10, 240)     # Red enemy
        viewport[280:420, 620:820] = (20, 220, 20)    # Friendly green
    frame[vy1:vy2, vx1:vx2] = viewport

    return frame


def test_milestone1_end_to_end_offline_pipeline(tmp_path: Path):
    cfg = load_config(PROJECT_ROOT / "config.example.yaml")
    profile = load_hud_profile(PROJECT_ROOT / "profiles/classic_16x9.yaml")
    map_profile = load_map_profile(PROJECT_ROOT / "maps/last_refuge.yaml")
    playbook = load_playbook(PROJECT_ROOT / "playbooks/night_elf.yaml")

    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    db_path = tmp_path / "milestone1_coach.db"

    # Build ordered 1920x1080 synthetic PNG match timeline on disk.
    # Each entry: (timestamp_s, frame_bgr)
    timeline: list[tuple[float, np.ndarray]] = [
        # Frame 0: match start at t=0.0s (all camps alive, 12/20 food)
        (
            0.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=350,
                lumber=120,
                food_text="12/20",
                hero1_hp=1.0,
                camera_xy=(0.10, 0.10),
                viewport_mode="quiet",
            ),
        ),
        # Frames 1-3: t=199.0..200.0s -> NE 38/40 in UNKNOWN posture -> supply_guard fires!
        (
            199.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=260,
                lumber=185,
                food_text="38/40",
                hero1_hp=0.90,
                camera_xy=(0.10, 0.10),
                viewport_mode="quiet",
            ),
        ),
        (
            199.5,
            _render_game_frame(
                profile,
                map_profile,
                gold=270,
                lumber=190,
                food_text="38/40",
                hero1_hp=0.90,
                camera_xy=(0.10, 0.10),
                viewport_mode="quiet",
            ),
        ),
        (
            200.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=280,
                lumber=195,
                food_text="38/40",
                hero1_hp=0.90,
                camera_xy=(0.10, 0.10),
                viewport_mode="quiet",
            ),
        ),
        # Frame 4: t=202.0s (after player double-taps 5 -> FAST_TECH) -> supply_guard suppressed!
        (
            202.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=295,
                lumber=205,
                food_text="38/40",
                hero1_hp=0.88,
                camera_xy=(0.10, 0.10),
                viewport_mode="quiet",
            ),
        ),
        # Frames 5-7: t=210.0..211.0s -> MF_CREEPING at natural, natural_shop_green dot disappears!
        (
            210.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=310,
                lumber=215,
                food_text="38/40",
                hero1_hp=0.80,
                camera_xy=(0.38, 0.38),
                cleared_camps={"natural_shop_green"},
                viewport_mode="creeping",
            ),
        ),
        (
            210.5,
            _render_game_frame(
                profile,
                map_profile,
                gold=320,
                lumber=220,
                food_text="38/40",
                hero1_hp=0.78,
                camera_xy=(0.38, 0.38),
                cleared_camps={"natural_shop_green"},
                viewport_mode="creeping",
            ),
        ),
        (
            211.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=330,
                lumber=225,
                food_text="38/40",
                hero1_hp=0.76,
                camera_xy=(0.38, 0.38),
                cleared_camps={"natural_shop_green"},
                viewport_mode="creeping",
            ),
        ),
        # Frames 8-10: t=220.0..221.0s -> IN_BATTLE with hero HP 18% + idle_worker=True
        # Alternate viewport background brightness to produce real frame-to-frame battle motion.
        (
            220.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=340,
                lumber=230,
                food_text="38/40",
                hero1_hp=0.18,
                idle_worker=True,
                camera_xy=(0.50, 0.50),
                cleared_camps={"natural_shop_green"},
                viewport_mode="battle",
                viewport_bg=(185, 185, 185),
            ),
        ),
        (
            220.5,
            _render_game_frame(
                profile,
                map_profile,
                gold=345,
                lumber=235,
                food_text="38/40",
                hero1_hp=0.18,
                idle_worker=True,
                camera_xy=(0.50, 0.50),
                cleared_camps={"natural_shop_green"},
                viewport_mode="battle",
                viewport_bg=(30, 35, 30),
            ),
        ),
        (
            221.0,
            _render_game_frame(
                profile,
                map_profile,
                gold=350,
                lumber=240,
                food_text="38/40",
                hero1_hp=0.18,
                idle_worker=True,
                camera_xy=(0.50, 0.50),
                cleared_camps={"natural_shop_green"},
                viewport_mode="battle",
                viewport_bg=(195, 195, 195),
            ),
        ),
    ]

    for idx, (_, img) in enumerate(timeline):
        ok, encoded = cv2.imencode(".png", img)
        assert ok
        (frame_dir / f"frame_{idx:03d}.png").write_bytes(encoded.tobytes())

    hud_parser = HUDParser(profile=profile)
    minimap_watcher = MinimapWatcher(own_base_quadrant="top_left", map_profile=map_profile)
    activity_clf = ActivityClassifier(auto_scout_cooldown_seconds=15.0)
    smoother = StateSmoother(window=3)
    tracker = MatchTracker(player_race="night_elf", map_profile=map_profile)
    qr = QuickResponseController(config=cfg.quick_response)
    reflex = ReflexEngine(playbook=playbook)

    alerts_by_step: dict[int, list[str]] = {}
    states_by_step: dict[int, GameState] = {}

    with (
        ImageDirFrameSource(frame_dir, fps=2.0) as source,
        SessionStore(db_path) as store,
    ):
        session_id = store.start_session(player_race="night_elf", map_name=map_profile.map_name, enemy_race="undead")

        for step_idx, (ts_s, _) in enumerate(timeline):
            frame = source.grab()
            assert frame is not None
            assert frame.shape == (1080, 1920, 3)

            # Before step 4 (t=202.0s), player double-taps "5" (QR_5 -> fast_tech)
            if step_idx == 4:
                assert qr.on_key_down("5", now_ms=201_000.0, match_elapsed_s=201.0) == []
                qr_events = qr.on_key_down("5", now_ms=201_120.0, match_elapsed_s=201.12)
                assert len(qr_events) == 1
                qr_ev = qr_events[0]
                assert qr_ev.signal_id == "QR_5"
                assert qr_ev.semantic_action == "set_posture_fast_tech"

                effect = apply_quick_response(qr_ev, tracker, reflex, now_s=201.12)
                assert effect["posture"] == OpponentPosture.FAST_TECH
                assert tracker.opponent_posture == OpponentPosture.FAST_TECH

                store.log_event(
                    session_id,
                    elapsed_s=qr_ev.match_elapsed_s,
                    event_type="quick_response",
                    payload=qr_ev.model_dump(),
                )

            hud_res = hud_parser.parse(frame)
            mm_res = minimap_watcher.analyze(profile.crop(frame, "minimap"))
            act_res = activity_clf.classify(
                profile.crop(frame, "viewport"),
                mm_res,
                elapsed_seconds=ts_s,
                now=ts_s,
            )

            raw_state = hud_res.state.model_copy(
                update={
                    "activity": act_res.activity,
                    "viewport_enemy_spotted": act_res.viewport_enemy_spotted,
                    "camera_quadrant": mm_res.camera_quadrant,
                    "minimap_events": list(mm_res.events),
                }
            )
            smoothed = smoother.update(raw_state)
            game_state = tracker.update(smoothed, now=ts_s, minimap_analysis=mm_res)
            alerts = reflex.evaluate(game_state, now=ts_s)

            states_by_step[step_idx] = game_state
            alerts_by_step[step_idx] = [a.rule_id for a in alerts]

            for alert in alerts:
                store.log_alert(session_id, alert, lang="zh")

            for camp in game_state.camps.values():
                store.upsert_camp(session_id, camp)

        assert source.grab() is None
        store.finish_session(session_id, result="win", notes="M1 integration verification")

        # 1. At t=200.0s (step 3): NE 38/40 in UNKNOWN posture fired supply_guard
        state_3 = states_by_step[3]
        assert state_3.food_used == 38
        assert state_3.food_max == 40
        assert state_3.elapsed_seconds == 200.0
        assert state_3.opponent_posture == OpponentPosture.UNKNOWN
        assert "supply_guard" in alerts_by_step[3]

        # 2. At t=202.0s (step 4): after QR_5 -> FAST_TECH, supply_guard is SUPPRESSED
        state_4 = states_by_step[4]
        assert state_4.food_used == 38
        assert state_4.food_max == 40
        assert state_4.opponent_posture == OpponentPosture.FAST_TECH
        assert "supply_guard" not in alerts_by_step[4]

        # 3. At t=211.0s (step 7): natural_shop_green cleared during MF_CREEPING -> CLEARED_BY_ME
        state_7 = states_by_step[7]
        assert state_7.activity == ActivityState.MF_CREEPING
        assert state_7.camps["natural_shop_green"].status == CampStatus.CLEARED_BY_ME
        persisted_camps = store.get_camps(session_id)
        assert persisted_camps["natural_shop_green"].status == CampStatus.CLEARED_BY_ME
        assert persisted_camps["own_main_green_trolls"].status == CampStatus.ALIVE

        # 4. At t=221.0s (step 10): IN_BATTLE + hero HP 18% + idle_worker=True
        #    -> hero_low_hp (CRITICAL) fires, macro/idle alerts suppressed!
        state_10 = states_by_step[10]
        assert state_10.activity == ActivityState.IN_BATTLE
        assert state_10.idle_worker is True
        assert len(state_10.heroes) == 1
        assert state_10.heroes[0].hp_pct < 0.25
        assert alerts_by_step[10] == ["hero_low_hp"]

        summary = store.recent_weakness_summary(player_race="night_elf", enemy_race="undead")
        assert summary["supply_guard"] >= 1
        assert summary["hero_low_hp"] >= 1
        assert "idle_worker" not in summary

    # Direct SQLite verification of match_events and alerts rows
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        ev_rows = conn.execute("SELECT event_type, payload_json FROM match_events").fetchall()
        assert len(ev_rows) == 1
        assert ev_rows[0]["event_type"] == "quick_response"
        payload = json.loads(ev_rows[0]["payload_json"])
        assert payload["signal_id"] == "QR_5"
        assert payload["semantic_action"] == "set_posture_fast_tech"

        critical_rows = conn.execute(
            "SELECT rule_id, priority FROM alerts WHERE rule_id = 'hero_low_hp'"
        ).fetchall()
        assert len(critical_rows) >= 1
        assert all(int(r["priority"]) == int(AlertPriority.CRITICAL) for r in critical_rows)
    finally:
        conn.close()
