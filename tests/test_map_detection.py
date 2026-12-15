from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import pytest

from war3_solo_coach.app import CoachApp
from war3_solo_coach.capture.base import (
    HUDProfile,
    MapCampDef,
    MapCreepProfile,
    load_hud_profile,
    load_map_profile,
)
from war3_solo_coach.cli import main as cli_main
from war3_solo_coach.config import AppConfig
from war3_solo_coach.perception import (
    DetectedCreepDot,
    MapDetector,
    MinimapWatcher,
    build_map_profile_from_minimap,
    detect_creep_dots,
    extract_map_profile_from_image,
    load_map_profiles_from_dir,
)
from war3_solo_coach.state.models import CampStatus, GameState, OpponentPosture
from war3_solo_coach.state.store import SessionStore
from war3_solo_coach.state.tracker import MatchTracker
from war3_solo_coach.voice.tts import ConsoleTTSBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
MAPS_DIR = REPO_ROOT / "maps"
CLASSIC_16X9_PATH = REPO_ROOT / "profiles" / "classic_16x9.yaml"

EXPECTED_MAP_NAMES = {
    "Amazonia",
    "AutumnLeaves",
    "ConcealedHill",
    "EchoIsles",
    "Hammerfall",
    "LastRefuge",
    "NorthernIsles",
    "TerenasStandLV",
    "Tidehunters",
    "TurtleRock",
    "TwistedMeadows",
}

_TIER_BGR: dict[str, tuple[int, int, int]] = {
    "green": (25, 225, 25),
    "orange": (15, 145, 250),
    "red": (15, 15, 235),
}


def _render_minimap_from_profile(
    profile: MapCreepProfile,
    *,
    size: tuple[int, int] = (260, 260),
    dot_radius: int = 4,
    cleared_camps: set[str] | None = None,
    camera_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    h, w = size
    cleared = cleared_camps or set()
    minimap = np.full((h, w, 3), (20, 30, 22), dtype=np.uint8)
    for camp in profile.camps:
        if camp.camp_id in cleared:
            continue
        cx = int(round(camp.x * w))
        cy = int(round(camp.y * h))
        cv2.circle(minimap, (cx, cy), dot_radius, _TIER_BGR[camp.tier], -1)
    if camera_xy is not None:
        px = int(round(camera_xy[0] * w))
        py = int(round(camera_xy[1] * h))
        pts = np.array(
            [
                [px - 17, py - 12],
                [px + 17, py - 12],
                [px + 13, py + 12],
                [px - 13, py + 12],
            ],
            dtype=np.int32,
        )
        cv2.polylines(minimap, [pts], isClosed=True, color=(255, 255, 255), thickness=2)
    return minimap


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


def _render_game_frame(
    hud_profile: HUDProfile,
    map_profile: MapCreepProfile | None = None,
    *,
    gold: int = 420,
    lumber: int = 150,
    food_text: str = "12/20",
    camera_xy: tuple[float, float] = (0.08, 0.08),
    cleared_camps: set[str] | None = None,
    viewport_shift: int = 0,
) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (12, 14, 16), dtype=np.uint8)
    _draw_roi_text(frame, hud_profile.rois["gold"].to_pixels(1920, 1080), str(gold), (0, 215, 255))
    _draw_roi_text(frame, hud_profile.rois["lumber"].to_pixels(1920, 1080), str(lumber), (240, 240, 240))
    _draw_roi_text(frame, hud_profile.rois["food"].to_pixels(1920, 1080), food_text, (245, 245, 245))
    _draw_roi_text(
        frame,
        hud_profile.rois["upkeep"].to_pixels(1920, 1080),
        "No Upkeep",
        (30, 210, 30),
        thickness=2,
    )
    _draw_bar(frame, hud_profile.rois["hero_1_hp"].to_pixels(1920, 1080), 1.0, (20, 220, 20))
    _draw_bar(frame, hud_profile.rois["hero_1_mp"].to_pixels(1920, 1080), 0.7, (235, 110, 20))

    mx1, my1, mx2, my2 = hud_profile.rois["minimap"].to_pixels(1920, 1080)
    mh, mw = my2 - my1, mx2 - mx1
    if map_profile is not None:
        minimap = _render_minimap_from_profile(
            map_profile,
            size=(mh, mw),
            dot_radius=4,
            cleared_camps=cleared_camps,
            camera_xy=camera_xy,
        )
    else:
        minimap = np.full((mh, mw, 3), (20, 30, 22), dtype=np.uint8)
    frame[my1:my2, mx1:mx2] = minimap

    vx1, vy1, vx2, vy2 = hud_profile.rois["viewport"].to_pixels(1920, 1080)
    viewport = np.full((vy2 - vy1, vx2 - vx1, 3), (30, 40, 30), dtype=np.uint8)
    # Subtle animated tile so PauseDetector sees live motion across ticks.
    shift = (viewport_shift * 37) % max(1, (vx2 - vx1 - 80))
    viewport[40:100, shift : shift + 60] = (50, 90, 60)
    frame[vy1:vy2, vx1:vx2] = viewport
    return frame


# ---------------------------------------------------------------------------
# 1. KK Platform 1.27 1v1 Map Pool Schema & Loading Tests
# ---------------------------------------------------------------------------


def test_all_11_kk_maps_load_cleanly_with_valid_schemas_and_all_tiers():
    yaml_files = sorted(MAPS_DIR.glob("*.yaml"))
    assert len(yaml_files) == 11

    profiles = load_map_profiles_from_dir(MAPS_DIR)
    assert len(profiles) == 11
    assert {p.map_name for p in profiles} == EXPECTED_MAP_NAMES

    for path in yaml_files:
        profile = load_map_profile(path)
        assert isinstance(profile, MapCreepProfile)
        assert profile.map_name in EXPECTED_MAP_NAMES
        assert len(profile.camps) >= 10

        camp_ids = [c.camp_id for c in profile.camps]
        assert len(camp_ids) == len(set(camp_ids)), f"Duplicate camp_id in {path.name}"

        tiers = {c.tier for c in profile.camps}
        assert tiers == {"green", "orange", "red"}, f"Missing tier in {path.name}: {tiers}"

        quadrants = {c.quadrant for c in profile.camps}
        assert quadrants == {"own_main", "natural", "center", "enemy_half"}, (
            f"Missing quadrant in {path.name}: {quadrants}"
        )

        for camp in profile.camps:
            assert 0.0 <= camp.x <= 1.0
            assert 0.0 <= camp.y <= 1.0
            assert 0.005 <= camp.radius <= 0.25


def test_load_map_profiles_from_dir_skips_invalid_files(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    valid = tmp_path / "01_valid.yaml"
    valid.write_text((MAPS_DIR / "last_refuge.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    broken = tmp_path / "02_broken.yml"
    broken.write_text("map_name: Broken\ncamps: []\n", encoding="utf-8")
    non_yaml = tmp_path / "readme.txt"
    non_yaml.write_text("ignore me", encoding="utf-8")

    with caplog.at_level("WARNING"):
        profiles = load_map_profiles_from_dir(tmp_path)

    assert len(profiles) == 1
    assert profiles[0].map_name == "LastRefuge"
    assert any("02_broken.yml" in rec.message for rec in caplog.records)
    assert load_map_profiles_from_dir(tmp_path / "nonexistent") == []


# ---------------------------------------------------------------------------
# 2. Dot Detection & Pairwise Distinguishability Across All 11 Maps
# ---------------------------------------------------------------------------


def test_detect_creep_dots_filters_noise_oversized_blobs_and_handles_bgra():
    # Empty / invalid inputs (including 4D arrays) return []
    assert detect_creep_dots(np.empty((0, 0, 3), dtype=np.uint8)) == []
    assert detect_creep_dots(np.zeros((20, 20), dtype=np.uint8)) == []
    assert detect_creep_dots(np.zeros((1, 20, 20, 3), dtype=np.uint8)) == []

    minimap = np.full((256, 256, 3), (18, 28, 20), dtype=np.uint8)
    # 1 valid green, 1 valid orange, 1 valid red
    cv2.circle(minimap, (50, 60), 4, _TIER_BGR["green"], -1)
    cv2.circle(minimap, (130, 120), 4, _TIER_BGR["orange"], -1)
    cv2.circle(minimap, (200, 190), 4, _TIER_BGR["red"], -1)
    # 1px noise speck (filtered out)
    minimap[10, 10] = _TIER_BGR["green"]
    # Huge red army/building cluster (> 1.5% of area = > 983 px) -> filtered out
    cv2.rectangle(minimap, (10, 180), (60, 240), _TIER_BGR["red"], -1)

    dots = detect_creep_dots(minimap)
    assert len(dots) == 3
    assert [d.tier for d in dots] == ["green", "orange", "red"]
    assert all(isinstance(d, DetectedCreepDot) for d in dots)

    # BGRA 4-channel input produces identical results
    bgra = cv2.cvtColor(minimap, cv2.COLOR_BGR2BGRA)
    dots_bgra = detect_creep_dots(bgra)
    assert dots_bgra == dots


def test_map_detector_identifies_all_11_maps_with_100_percent_accuracy():
    profiles = load_map_profiles_from_dir(MAPS_DIR)
    assert len(profiles) == 11

    for expected in profiles:
        minimap = _render_minimap_from_profile(expected, size=(260, 260), dot_radius=4)
        detector = MapDetector(profiles, confirm_frames=2)

        # Frame 1 starts confirmation streak -> not locked yet
        first = detector.observe(minimap, elapsed_seconds=1.0)
        assert first is None
        assert detector.detected_profile is None

        # Frame 2 confirms and locks the exact expected map
        second = detector.observe(minimap, elapsed_seconds=2.0)
        assert second is not None, f"Failed to detect {expected.map_name}"
        assert second.map_name == expected.map_name, (
            f"Misclassified {expected.map_name} as {second.map_name}"
        )
        assert detector.last_score >= 0.90

        # Once locked, subsequent calls return the locked profile immediately
        third = detector.observe(np.zeros((260, 260, 3), dtype=np.uint8), elapsed_seconds=99.0)
        assert third is second


def test_map_detector_returns_none_for_unknown_map_and_late_elapsed():
    profiles = load_map_profiles_from_dir(MAPS_DIR)
    detector = MapDetector(profiles, confirm_frames=2, max_elapsed_seconds=45.0)

    # Totally unfamiliar constellation (vertical stripe of camps along x=0.50 + corners)
    unknown_minimap = np.full((260, 260, 3), (20, 30, 22), dtype=np.uint8)
    weird_dots = [
        (0.08, 0.50, "red"),
        (0.25, 0.50, "green"),
        (0.42, 0.50, "red"),
        (0.58, 0.50, "green"),
        (0.75, 0.50, "red"),
        (0.92, 0.50, "green"),
        (0.50, 0.08, "red"),
        (0.50, 0.25, "green"),
        (0.50, 0.75, "green"),
        (0.50, 0.92, "red"),
    ]
    for nx, ny, tier in weird_dots:
        cv2.circle(
            unknown_minimap,
            (int(round(nx * 260)), int(round(ny * 260))),
            4,
            _TIER_BGR[tier],
            -1,
        )

    for t in (1.0, 2.0, 3.0, 4.0):
        assert detector.observe(unknown_minimap, elapsed_seconds=t) is None
    assert detector.detected_profile is None

    # Past max_elapsed_seconds -> never detects even a valid map
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    amazonia_minimap = _render_minimap_from_profile(amazonia)
    assert detector.observe(amazonia_minimap, elapsed_seconds=50.0) is None
    assert detector.observe(amazonia_minimap, elapsed_seconds=51.0) is None
    assert detector.detected_profile is None


# ---------------------------------------------------------------------------
# 3. extract_map_profile_from_image & CLI map-from-image Tests
# ---------------------------------------------------------------------------


def test_extract_map_profile_from_image_and_cli_with_non_ascii_path_and_preview(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    frame = _render_game_frame(hud_profile, amazonia, camera_xy=(0.06, 0.06))

    # Save screenshot inside a non-ASCII directory (Windows UTF-8 path safety check)
    cn_dir = tmp_path / "截图_测试"
    cn_dir.mkdir()
    img_path = cn_dir / "亚马逊_开局.png"
    ok, encoded = cv2.imencode(".png", frame)
    assert ok
    img_path.write_bytes(encoded.tobytes())

    out_yaml = cn_dir / "amazonia_extracted.yaml"
    preview_png = cn_dir / "amazonia_preview.png"

    # Direct API call
    extracted = extract_map_profile_from_image(
        img_path,
        CLASSIC_16X9_PATH,
        map_name="AmazoniaExtracted",
        out_yaml=out_yaml,
        preview_path=preview_png,
    )
    assert extracted.map_name == "AmazoniaExtracted"
    assert len(extracted.camps) == len(amazonia.camps)
    assert out_yaml.is_file()
    assert preview_png.is_file()

    # Reload round-trip via load_map_profile
    reloaded = load_map_profile(out_yaml)
    assert reloaded == extracted

    # Verify preview PNG decodes cleanly
    decoded_preview = cv2.imdecode(np.frombuffer(preview_png.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert decoded_preview is not None
    assert decoded_preview.shape[0] > 0 and decoded_preview.shape[1] > 0

    # Extracted profile matches the source minimap with F1 == 1.0
    detector = MapDetector([reloaded], confirm_frames=1)
    assert detector.observe(hud_profile.crop(frame, "minimap")) is not None
    assert detector.last_score == pytest.approx(1.0)

    # CLI subcommand invocation
    cli_yaml = cn_dir / "cli_out.yaml"
    cli_preview = cn_dir / "cli_preview.png"
    rc = cli_main(
        [
            "map-from-image",
            str(img_path),
            "--name",
            "AmazoniaCLI",
            "--output",
            str(cli_yaml),
            "--profile",
            str(CLASSIC_16X9_PATH),
            "--preview",
            str(cli_preview),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "AmazoniaCLI" in captured.out
    assert "green=" in captured.out and "orange=" in captured.out and "red=" in captured.out
    assert cli_yaml.is_file()
    assert cli_preview.is_file()
    assert load_map_profile(cli_yaml).map_name == "AmazoniaCLI"

    # CLI returns 1 on missing file
    rc_missing = cli_main(
        [
            "map-from-image",
            str(tmp_path / "does_not_exist.png"),
            "--name",
            "Missing",
            "--output",
            str(tmp_path / "missing.yaml"),
        ]
    )
    assert rc_missing == 1

    # CLI returns 1 when screenshot has 0 creep dots on minimap
    blank_frame = _render_game_frame(hud_profile, map_profile=None)
    blank_img = tmp_path / "blank.png"
    ok_b, enc_b = cv2.imencode(".png", blank_frame)
    assert ok_b
    blank_img.write_bytes(enc_b.tobytes())

    rc_empty = cli_main(
        [
            "map-from-image",
            str(blank_img),
            "--name",
            "EmptyMap",
            "--output",
            str(tmp_path / "empty.yaml"),
            "--profile",
            str(CLASSIC_16X9_PATH),
        ]
    )
    assert rc_empty == 1
    assert not (tmp_path / "empty.yaml").exists()


def test_build_map_profile_from_minimap_assigns_deterministic_quadrants_and_ids():
    minimap = np.full((200, 200, 3), (20, 30, 22), dtype=np.uint8)
    # own_main (x<0.35, y<0.35), natural (x+y<0.85), center (else), enemy_half (x>0.65, y>0.65)
    cv2.circle(minimap, (40, 40), 4, _TIER_BGR["green"], -1)    # (0.20, 0.20) -> own_main
    cv2.circle(minimap, (30, 100), 4, _TIER_BGR["orange"], -1)  # (0.15, 0.50) -> natural (sum=0.65)
    cv2.circle(minimap, (100, 100), 4, _TIER_BGR["red"], -1)    # (0.50, 0.50) -> center (sum=1.00)
    cv2.circle(minimap, (160, 160), 4, _TIER_BGR["green"], -1)  # (0.80, 0.80) -> enemy_half

    profile = build_map_profile_from_minimap(minimap, map_name="QuadrantTest")
    by_id = {c.camp_id: c for c in profile.camps}
    assert set(by_id.keys()) == {
        "own_main_green_1",
        "natural_orange_1",
        "center_red_1",
        "enemy_half_green_1",
    }
    assert by_id["own_main_green_1"].radius == pytest.approx(0.045)
    assert by_id["natural_orange_1"].radius == pytest.approx(0.050)
    assert by_id["center_red_1"].radius == pytest.approx(0.055)


# ---------------------------------------------------------------------------
# 4. Dynamic Binding Unit Tests (Tracker, MinimapWatcher, SessionStore)
# ---------------------------------------------------------------------------


def test_dynamic_map_binding_preserves_tracker_state_and_updates_store():
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    turtle_rock = load_map_profile(MAPS_DIR / "turtle_rock.yaml")

    tracker = MatchTracker(player_race="night_elf", map_profile=None)
    tracker.set_enemy_race("orc")
    tracker.set_opponent_posture(OpponentPosture.FAST_TECH)

    raw = GameState(in_game=True, gold=400, lumber=150, food_used=15, food_max=20)
    s1 = tracker.update(raw, now=10.0)
    s2 = tracker.update(raw, now=18.5)
    assert s1.elapsed_seconds == pytest.approx(0.0)
    assert s2.elapsed_seconds == pytest.approx(8.5)
    assert tracker.camps == {}

    # Binding map mid-match seeds camps without touching match clock, floating gold, enemy_race, or posture
    rich = GameState(in_game=True, gold=650, lumber=150, food_used=15, food_max=20)
    tracker.update(rich, now=25.0)
    assert tracker._floating_gold_seconds > 0.0
    prev_floating_gold = tracker._floating_gold_seconds

    tracker.set_map_profile(amazonia)
    assert tracker.match_start_ts == pytest.approx(10.0)
    assert tracker.elapsed_seconds == pytest.approx(15.0)
    assert tracker._floating_gold_seconds == pytest.approx(prev_floating_gold)
    assert tracker.enemy_race == "orc"
    assert tracker.opponent_posture == OpponentPosture.FAST_TECH
    assert len(tracker.camps) == len(amazonia.camps)
    assert all(c.status == CampStatus.ALIVE for c in tracker.camps.values())

    # MinimapWatcher dynamic binding
    watcher = MinimapWatcher(map_profile=None)
    minimap = _render_minimap_from_profile(turtle_rock)
    assert watcher.analyze(minimap).camp_dot_visible == {}
    watcher.set_map_profile(turtle_rock)
    vis = watcher.analyze(minimap).camp_dot_visible
    assert len(vis) == len(turtle_rock.camps)
    assert all(vis.values())

    # SessionStore.update_session_map
    with SessionStore(":memory:") as store:
        sid = store.start_session(player_race="night_elf", map_name="")
        store.update_session_map(sid, "Amazonia")
        row = store._conn.execute("SELECT map_name FROM sessions WHERE id = ?", (sid,)).fetchone()
        assert row is not None
        assert row["map_name"] == "Amazonia"


# ---------------------------------------------------------------------------
# 5. CoachApp End-to-End Auto-Map Detection Across Two Back-to-Back Matches
# ---------------------------------------------------------------------------


def test_coach_app_auto_detects_back_to_back_matches_across_f9_reset(tmp_path: Path):
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    turtle_rock = load_map_profile(MAPS_DIR / "turtle_rock.yaml")
    db_path = tmp_path / "coach.db"

    cfg = AppConfig(
        language="en",
        race="night_elf",
        profile=str(CLASSIC_16X9_PATH),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
        maps_dir=str(MAPS_DIR),
        map_profile=None,
        db_path=str(db_path),
    )

    async def _run() -> None:
        async with CoachApp(
            cfg,
            tts=ConsoleTTSBackend(),
            enable_vlm=False,
            enable_hotkeys=False,
        ) as app:
            assert app.map_profile is None
            assert app.map_detector is not None
            assert len(app.map_detector.profiles) == 11

            # --- Match 1: Amazonia ---
            frame_a1 = _render_game_frame(hud_profile, amazonia, viewport_shift=0)
            frame_a2 = _render_game_frame(hud_profile, amazonia, viewport_shift=1)
            await app.process_frame(frame_a1, elapsed_s=1.0, await_tts=True)
            assert app.map_profile is None  # confirm_frames=2

            await app.process_frame(frame_a2, elapsed_s=2.0, await_tts=True)
            assert app.map_profile is not None
            assert app.map_profile.map_name == "Amazonia"
            assert app.minimap_watcher.map_profile is app.map_profile
            assert app.tracker.map_profile is app.map_profile
            assert len(app.tracker.camps) == len(amazonia.camps)
            match1_id = app.session_id
            assert match1_id is not None

            # Verify camp clearing works on auto-detected Amazonia
            cleared_id = amazonia.camps[0].camp_id
            frame_a3 = _render_game_frame(
                hud_profile,
                amazonia,
                cleared_camps={cleared_id},
                viewport_shift=2,
            )
            await app.process_frame(frame_a3, elapsed_s=3.0, await_tts=True)
            assert app.tracker.camps[cleared_id].status in (
                CampStatus.CLEARED_BY_ME,
                CampStatus.CLEARED_BY_ENEMY,
            )

            # --- F9 Reset ---
            app.enqueue_reset()
            frame_reset = _render_game_frame(hud_profile, amazonia, viewport_shift=3)
            await app.process_frame(frame_reset, elapsed_s=4.0, await_tts=True)
            assert app.map_profile is None
            assert app.minimap_watcher.map_profile is None
            assert app.tracker.map_profile is None
            assert app.tracker.camps == {}

            # --- Match 2: TurtleRock ---
            frame_t1 = _render_game_frame(hud_profile, turtle_rock, viewport_shift=4)
            frame_t2 = _render_game_frame(hud_profile, turtle_rock, viewport_shift=5)
            await app.process_frame(frame_t1, elapsed_s=1.0, await_tts=True)
            assert app.map_profile is None

            await app.process_frame(frame_t2, elapsed_s=2.0, await_tts=True)
            assert app.map_profile is not None
            assert app.map_profile.map_name == "TurtleRock"
            assert app.minimap_watcher.map_profile is app.map_profile
            assert app.tracker.map_profile is app.map_profile
            assert len(app.tracker.camps) == len(turtle_rock.camps)
            match2_id = app.session_id
            assert match2_id is not None
            assert match2_id != match1_id

    asyncio.run(_run())

    # Inspect SQLite sessions and map_detected events
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        sessions = conn.execute("SELECT id, map_name, result FROM sessions ORDER BY id ASC").fetchall()
        assert len(sessions) == 2
        assert sessions[0]["map_name"] == "Amazonia"
        assert sessions[0]["result"] == "manual_reset"
        assert sessions[1]["map_name"] == "TurtleRock"

        events = conn.execute(
            "SELECT session_id, event_type, payload_json FROM match_events WHERE event_type = 'map_detected' ORDER BY id ASC"
        ).fetchall()
        assert len(events) == 2
        assert "Amazonia" in events[0]["payload_json"]
        assert "TurtleRock" in events[1]["payload_json"]


# ---------------------------------------------------------------------------
# 6. Pinned --map Overrides Auto-Detection & Persists Across Resets
# ---------------------------------------------------------------------------


def test_pinned_map_profile_overrides_auto_detection_and_persists_across_reset(tmp_path: Path):
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    last_refuge_path = MAPS_DIR / "last_refuge.yaml"
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    db_path = tmp_path / "pinned.db"

    cfg = AppConfig(
        language="en",
        race="night_elf",
        profile=str(CLASSIC_16X9_PATH),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
        maps_dir=str(MAPS_DIR),
        map_profile=str(last_refuge_path),
        db_path=str(db_path),
    )

    async def _run() -> None:
        async with CoachApp(
            cfg,
            tts=ConsoleTTSBackend(),
            enable_vlm=False,
            enable_hotkeys=False,
        ) as app:
            assert app.map_profile is not None
            assert app.map_profile.map_name == "LastRefuge"
            assert app.map_detector is None

            # Even when frames show Amazonia, pinned LastRefuge must remain active
            for idx in range(3):
                frame = _render_game_frame(hud_profile, amazonia, viewport_shift=idx)
                await app.process_frame(frame, elapsed_s=float(idx + 1), await_tts=True)
                assert app.map_profile is not None
                assert app.map_profile.map_name == "LastRefuge"

            # F9 reset must keep pinned LastRefuge intact for the next match
            app.enqueue_reset()
            await app.process_frame(
                _render_game_frame(hud_profile, amazonia, viewport_shift=4),
                elapsed_s=5.0,
                await_tts=True,
            )
            assert app.map_profile is not None
            assert app.map_profile.map_name == "LastRefuge"
            assert app.minimap_watcher.map_profile is app.map_profile
            assert app.tracker.map_profile is app.map_profile

            await app.process_frame(
                _render_game_frame(hud_profile, amazonia, viewport_shift=5),
                elapsed_s=1.0,
                await_tts=True,
            )
            assert app.map_profile.map_name == "LastRefuge"

    asyncio.run(_run())

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        sessions = conn.execute("SELECT map_name FROM sessions ORDER BY id ASC").fetchall()
        assert len(sessions) == 2
        assert [row["map_name"] for row in sessions] == ["LastRefuge", "LastRefuge"]
        detected_events = conn.execute(
            "SELECT COUNT(*) FROM match_events WHERE event_type = 'map_detected'"
        ).fetchone()[0]
        assert detected_events == 0


# ---------------------------------------------------------------------------
# 7. Regression Tests: No False Base-Under-Attack / Auto-Scout, Auto-Resets & Validation
# ---------------------------------------------------------------------------


class _CountingStrategist:
    """Stub Tier 2 Strategist tracking any auto_scout or periodic VLM calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.memory_notes: list[str] = []
        self.detected_enemy_race: str | None = None
        self.detected_posture: OpponentPosture | None = None

    def reset(self) -> None:
        self.memory_notes.clear()
        self.detected_enemy_race = None
        self.detected_posture = None

    async def advise(self, state, frame, *, trigger_reason, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(str(trigger_reason))
        return None

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize("map_file", ["amazonia.yaml", "last_refuge.yaml"])
def test_no_false_base_under_attack_or_auto_scout_during_map_auto_detection(
    tmp_path: Path,
    map_file: str,
):
    """SW red camps must NEVER trigger false CRITICAL base_under_attack or auto_scout on Frames 1-2."""
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    target_map = load_map_profile(MAPS_DIR / map_file)
    strategist = _CountingStrategist()

    cfg = AppConfig(
        language="en",
        race="night_elf",
        profile=str(CLASSIC_16X9_PATH),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
        maps_dir=str(MAPS_DIR),
        map_profile=None,
        db_path=str(tmp_path / f"{target_map.map_name}.db"),
    )

    async def _run() -> None:
        async with CoachApp(
            cfg,
            tts=ConsoleTTSBackend(),
            strategist=strategist,  # type: ignore[arg-type]
            enable_vlm=True,
            enable_hotkeys=False,
        ) as app:
            for idx in range(3):
                frame = _render_game_frame(hud_profile, target_map, viewport_shift=idx)
                alerts = await app.process_frame(frame, elapsed_s=float(idx + 1), await_tts=True)
                await asyncio.sleep(0)
                assert all(a.rule_id != "base_under_attack" for a in alerts), (
                    f"False base_under_attack on frame {idx + 1} for {target_map.map_name}"
                )

            assert app.map_profile is not None
            assert app.map_profile.map_name == target_map.map_name
            assert app._last_camp_statuses == {
                c.camp_id: CampStatus.ALIVE for c in target_map.camps
            }
            assert strategist.calls == [], f"Unexpected VLM auto_scout triggers: {strategist.calls}"

            # Real attack_ping brightness flash in own_main MUST still trigger base_under_attack!
            ping_frame = _render_game_frame(hud_profile, target_map, viewport_shift=4)
            mx1, my1, mx2, my2 = hud_profile.rois["minimap"].to_pixels(1920, 1080)
            mh, mw = my2 - my1, mx2 - mx1
            # Bright flash in bottom-left own_main quadrant (away from camera box)
            cv2.circle(
                ping_frame[my1:my2, mx1:mx2],
                (int(mw * 0.12), int(mh * 0.90)),
                6,
                (250, 250, 250),
                -1,
            )
            ping_alerts = await app.process_frame(ping_frame, elapsed_s=4.0, await_tts=True)
            assert any(a.rule_id == "base_under_attack" for a in ping_alerts)

    asyncio.run(_run())


def test_real_attack_ping_still_fires_during_map_detector_warmup(tmp_path: Path):
    """During the brief warmup window (obs < confirm_frames), attack_ping is NOT suppressed."""
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    profiles = load_map_profiles_from_dir(MAPS_DIR)

    cfg = AppConfig(
        language="en",
        race="night_elf",
        profile=str(CLASSIC_16X9_PATH),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
        maps_dir=str(MAPS_DIR),
        map_profile=None,
        db_path=str(tmp_path / "warmup_ping.db"),
    )

    async def _run() -> None:
        detector = MapDetector(profiles, confirm_frames=3)
        async with CoachApp(
            cfg,
            tts=ConsoleTTSBackend(),
            map_detector=detector,
            enable_vlm=False,
            enable_hotkeys=False,
        ) as app:
            # Frame 1 (obs=1 < 3): SW red camp suppressed -> no false alert
            f1 = _render_game_frame(hud_profile, amazonia, viewport_shift=0)
            a1 = await app.process_frame(f1, elapsed_s=1.0, await_tts=True)
            assert all(a.rule_id != "base_under_attack" for a in a1)
            assert app.map_profile is None

            # Frame 2 (obs=2 < 3): still warming up, but a real attack_ping MUST still fire!
            f2 = _render_game_frame(hud_profile, amazonia, viewport_shift=1)
            mx1, my1, mx2, my2 = hud_profile.rois["minimap"].to_pixels(1920, 1080)
            mh, mw = my2 - my1, mx2 - mx1
            cv2.circle(
                f2[my1:my2, mx1:mx2],
                (int(mw * 0.12), int(mh * 0.90)),
                6,
                (250, 250, 250),
                -1,
            )
            a2 = await app.process_frame(f2, elapsed_s=2.0, await_tts=True)
            assert app.map_profile is None
            assert any(a.rule_id == "base_under_attack" for a in a2)

    asyncio.run(_run())


def test_opening_signature_auto_reset_does_not_leak_match1_camps_into_match2(tmp_path: Path):
    """Opening-signature auto-reset (Amazonia -> TurtleRock) leaks zero Match 1 camps into Match 2."""
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    turtle_rock = load_map_profile(MAPS_DIR / "turtle_rock.yaml")
    db_path = tmp_path / "opening_reset.db"

    cfg = AppConfig(
        language="en",
        race="night_elf",
        profile=str(CLASSIC_16X9_PATH),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
        maps_dir=str(MAPS_DIR),
        map_profile=None,
        db_path=str(db_path),
    )

    async def _run() -> None:
        async with CoachApp(
            cfg,
            tts=ConsoleTTSBackend(),
            enable_vlm=False,
            enable_hotkeys=False,
        ) as app:
            # Match 1: Amazonia, auto-detected by Frame 2
            await app.process_frame(
                _render_game_frame(hud_profile, amazonia, gold=300, lumber=200, food_text="25/30", viewport_shift=0),
                elapsed_s=1.0,
                await_tts=True,
            )
            await app.process_frame(
                _render_game_frame(hud_profile, amazonia, gold=300, lumber=200, food_text="25/30", viewport_shift=1),
                elapsed_s=2.0,
                await_tts=True,
            )
            assert app.map_profile is not None and app.map_profile.map_name == "Amazonia"

            # Advance Match 1 past 120s and clear a camp on Amazonia
            cleared_id = amazonia.camps[0].camp_id
            await app.process_frame(
                _render_game_frame(
                    hud_profile,
                    amazonia,
                    gold=320,
                    lumber=220,
                    food_text="35/40",
                    cleared_camps={cleared_id},
                    viewport_shift=2,
                ),
                elapsed_s=130.0,
                await_tts=True,
            )
            assert app.tracker.camps[cleared_id].status in (
                CampStatus.CLEARED_BY_ME,
                CampStatus.CLEARED_BY_ENEMY,
            )

            # Match 2 starts directly with opening signature (gold=500, lumber=150, food=5/12) on TurtleRock
            # 3 frames ensure StateSmoother median reflects opening values and triggers 2-frame opening auto-reset
            for step in range(4):
                await app.process_frame(
                    _render_game_frame(
                        hud_profile,
                        turtle_rock,
                        gold=500,
                        lumber=150,
                        food_text="5/12",
                        viewport_shift=3 + step,
                    ),
                    elapsed_s=131.0 + step,
                    await_tts=True,
                )

            # Match 2 should now be auto-detected as TurtleRock with clean camp statuses
            assert app.map_profile is not None
            assert app.map_profile.map_name == "TurtleRock"
            assert set(app._last_camp_statuses.keys()) == {c.camp_id for c in turtle_rock.camps}

    asyncio.run(_run())

    amazonia_camp_ids = {c.camp_id for c in amazonia.camps}
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        sessions = conn.execute("SELECT id, map_name FROM sessions ORDER BY id ASC").fetchall()
        assert len(sessions) == 2
        assert sessions[0]["map_name"] == "Amazonia"
        assert sessions[1]["map_name"] == "TurtleRock"
        match2_id = sessions[1]["id"]

        # Zero Match 1 camp_cleared events or camp_states leaked into Match 2
        m2_camp_events = conn.execute(
            "SELECT payload_json FROM match_events WHERE session_id = ? AND event_type = 'camp_cleared'",
            (match2_id,),
        ).fetchall()
        assert m2_camp_events == []

        m2_camp_rows = conn.execute(
            "SELECT camp_id FROM camp_states WHERE session_id = ?",
            (match2_id,),
        ).fetchall()
        assert all(row["camp_id"] not in amazonia_camp_ids for row in m2_camp_rows)


def test_off_game_auto_reset_clears_map_and_detects_next_match(tmp_path: Path):
    """Off-game reset (>10s off-game) resets MapDetector so Match 2 auto-detects cleanly."""
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    turtle_rock = load_map_profile(MAPS_DIR / "turtle_rock.yaml")
    db_path = tmp_path / "off_game_reset.db"
    menu_frame = np.full((1080, 1920, 3), (8, 8, 12), dtype=np.uint8)

    cfg = AppConfig(
        language="en",
        race="night_elf",
        profile=str(CLASSIC_16X9_PATH),
        playbook_dir=str(REPO_ROOT / "playbooks"),
        knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
        maps_dir=str(MAPS_DIR),
        map_profile=None,
        db_path=str(db_path),
    )

    async def _run() -> None:
        async with CoachApp(
            cfg,
            tts=ConsoleTTSBackend(),
            enable_vlm=False,
            enable_hotkeys=False,
        ) as app:
            # Match 1: Amazonia
            await app.process_frame(_render_game_frame(hud_profile, amazonia, viewport_shift=0), elapsed_s=1.0, await_tts=True)
            await app.process_frame(_render_game_frame(hud_profile, amazonia, viewport_shift=1), elapsed_s=2.0, await_tts=True)
            assert app.map_profile is not None and app.map_profile.map_name == "Amazonia"

            # Go off-game for >10s (3 frames to cross smoother majority + elapsed > 10s)
            await app.process_frame(menu_frame, elapsed_s=5.0, await_tts=True)
            await app.process_frame(menu_frame, elapsed_s=6.0, await_tts=True)
            await app.process_frame(menu_frame, elapsed_s=18.0, await_tts=True)
            assert app.map_profile is None
            assert app.tracker.camps == {}

            # Match 2: TurtleRock
            await app.process_frame(_render_game_frame(hud_profile, turtle_rock, viewport_shift=2), elapsed_s=20.0, await_tts=True)
            await app.process_frame(_render_game_frame(hud_profile, turtle_rock, viewport_shift=3), elapsed_s=21.0, await_tts=True)
            await app.process_frame(_render_game_frame(hud_profile, turtle_rock, viewport_shift=4), elapsed_s=22.0, await_tts=True)
            assert app.map_profile is not None and app.map_profile.map_name == "TurtleRock"

    asyncio.run(_run())

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        sessions = conn.execute("SELECT map_name FROM sessions ORDER BY id ASC").fetchall()
        assert [row["map_name"] for row in sessions] == ["Amazonia", "TurtleRock"]


def test_map_detector_validation_margin_rejection_alternating_streak_and_reset():
    # Parameter validation
    with pytest.raises(ValueError, match="min_match_score"):
        MapDetector([], min_match_score=-0.1)
    with pytest.raises(ValueError, match="min_match_score"):
        MapDetector([], min_match_score=1.5)
    with pytest.raises(ValueError, match="min_match_score"):
        MapDetector([], min_match_score=float("nan"))
    with pytest.raises(ValueError, match="min_margin"):
        MapDetector([], min_margin=-0.05)
    with pytest.raises(ValueError, match="confirm_frames"):
        MapDetector([], confirm_frames=0)
    with pytest.raises(ValueError, match="match_tolerance"):
        MapDetector([], match_tolerance=0.0)
    with pytest.raises(ValueError, match="max_elapsed_seconds"):
        MapDetector([], max_elapsed_seconds=-1.0)

    # Close-margin rejection: two nearly identical profiles differ by only 1 camp out of 6
    base_camps = [
        MapCampDef(camp_id="c1", tier="green", quadrant="own_main", x=0.20, y=0.20),
        MapCampDef(camp_id="c2", tier="green", quadrant="own_main", x=0.20, y=0.40),
        MapCampDef(camp_id="c3", tier="orange", quadrant="natural", x=0.40, y=0.20),
        MapCampDef(camp_id="c4", tier="orange", quadrant="center", x=0.50, y=0.50),
        MapCampDef(camp_id="c5", tier="red", quadrant="center", x=0.80, y=0.20),
    ]
    map_a = MapCreepProfile(
        map_name="CloneA",
        camps=[*base_camps, MapCampDef(camp_id="c6", tier="red", quadrant="enemy_half", x=0.80, y=0.80)],
    )
    map_b = MapCreepProfile(
        map_name="CloneB",
        camps=[*base_camps, MapCampDef(camp_id="c6", tier="red", quadrant="enemy_half", x=0.82, y=0.82)],
    )
    clone_detector = MapDetector([map_a, map_b], min_match_score=0.65, min_margin=0.10, confirm_frames=1)
    clone_minimap = _render_minimap_from_profile(map_a)
    assert clone_detector.observe(clone_minimap, elapsed_seconds=1.0) is None
    assert clone_detector.observation_count == 1

    # Streak resets when alternating between two distinct maps
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    turtle_rock = load_map_profile(MAPS_DIR / "turtle_rock.yaml")
    minimap_a = _render_minimap_from_profile(amazonia)
    minimap_t = _render_minimap_from_profile(turtle_rock)

    alt_detector = MapDetector([amazonia, turtle_rock], confirm_frames=2)
    assert alt_detector.observe(minimap_a, elapsed_seconds=1.0) is None
    assert alt_detector.observe(minimap_t, elapsed_seconds=2.0) is None
    assert alt_detector.observe(minimap_a, elapsed_seconds=3.0) is None
    assert alt_detector.detected_profile is None
    assert alt_detector.observation_count == 3
    # Second consecutive Amazonia locks cleanly
    locked = alt_detector.observe(minimap_a, elapsed_seconds=4.0)
    assert locked is not None and locked.map_name == "Amazonia"

    # reset() clears detected_profile, last_score, streak, and observation_count
    alt_detector.reset()
    assert alt_detector.detected_profile is None
    assert alt_detector.last_score == 0.0
    assert alt_detector.observation_count == 0


def test_extract_map_profile_from_image_rejects_empty_and_corrupt_files(tmp_path: Path):
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        extract_map_profile_from_image(
            empty_file,
            CLASSIC_16X9_PATH,
            map_name="Empty",
            out_yaml=tmp_path / "out1.yaml",
        )

    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not-a-valid-png-image")
    with pytest.raises(ValueError, match="Failed to decode"):
        extract_map_profile_from_image(
            corrupt_file,
            CLASSIC_16X9_PATH,
            map_name="Corrupt",
            out_yaml=tmp_path / "out2.yaml",
        )


def test_coach_app_handles_nonexistent_and_empty_maps_dir_cleanly(tmp_path: Path):
    hud_profile = load_hud_profile(CLASSIC_16X9_PATH)
    amazonia = load_map_profile(MAPS_DIR / "amazonia.yaml")
    empty_maps_dir = tmp_path / "empty_maps"
    empty_maps_dir.mkdir()

    for label, target_dir in (
        ("missing", tmp_path / "does_not_exist_maps"),
        ("empty", empty_maps_dir),
    ):
        cfg = AppConfig(
            language="en",
            race="night_elf",
            profile=str(CLASSIC_16X9_PATH),
            playbook_dir=str(REPO_ROOT / "playbooks"),
            knowledge_path=str(REPO_ROOT / "knowledge" / "war3-solo-coach.md"),
            maps_dir=str(target_dir),
            map_profile=None,
            db_path=str(tmp_path / f"{label}.db"),
        )

        async def _run(c: AppConfig = cfg) -> None:
            async with CoachApp(
                c,
                tts=ConsoleTTSBackend(),
                enable_vlm=False,
                enable_hotkeys=False,
            ) as app:
                assert app.map_detector is not None
                assert app.map_detector.profiles == []
                frame = _render_game_frame(hud_profile, amazonia, viewport_shift=0)
                await app.process_frame(frame, elapsed_s=1.0, await_tts=True)
                assert app.map_profile is None

        asyncio.run(_run())
