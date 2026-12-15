from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from war3_solo_coach.capture import load_hud_profile, load_map_profile
from war3_solo_coach.perception import (
    ActivityClassifier,
    ActivityObservation,
    DigitTemplateReader,
    HUDParser,
    HUDParseResult,
    MinimapAnalysis,
    MinimapWatcher,
    StateSmoother,
)
from war3_solo_coach.state.models import (
    ActivityState,
    CampStatus,
    CreepCampState,
    GameState,
    HeroState,
    MinimapEvent,
    UpkeepLevel,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers for synthetic test frame rendering
# ---------------------------------------------------------------------------


def _render_text_crop(
    text: str,
    color_bgr: tuple[int, int, int] = (255, 255, 255),
    width: int = 120,
    height: int = 32,
    font_scale: float = 0.65,
    thickness: int = 1,
    bg_bgr: tuple[int, int, int] = (15, 15, 15),
) -> np.ndarray:
    canvas = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    cv2.putText(
        canvas,
        text,
        (6, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color_bgr,
        thickness,
        cv2.LINE_AA,
    )
    return canvas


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
    w = x2 - x1
    filled_w = int(round(w * fill_ratio))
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


# ---------------------------------------------------------------------------
# 1. DigitTemplateReader Tests
# ---------------------------------------------------------------------------


def test_digit_reader_parses_integers_and_fractions_including_red_supply_block():
    reader = DigitTemplateReader.from_opencv_font(font_scale=0.65, thickness=1)

    val_485, conf_485 = reader.read_int(_render_text_crop("485", color_bgr=(0, 215, 255)))
    assert val_485 == 485
    assert conf_485 >= 0.75

    val_1205, conf_1205 = reader.read_int(_render_text_crop("1205", color_bgr=(255, 255, 255)))
    assert val_1205 == 1205
    assert conf_1205 >= 0.75

    frac_36_40, conf_frac = reader.read_fraction(_render_text_crop("36/40", color_bgr=(255, 255, 255)))
    assert frac_36_40 == (36, 40)
    assert conf_frac >= 0.75

    # Red supply-blocked food text (BGR pure bright red)
    frac_red, conf_red = reader.read_fraction(_render_text_crop("40/40", color_bgr=(20, 20, 235)))
    assert frac_red == (40, 40)
    assert conf_red >= 0.75


def test_digit_reader_returns_none_on_blank_and_noise_crops():
    reader = DigitTemplateReader.from_opencv_font()

    blank = np.full((30, 100, 3), (12, 12, 12), dtype=np.uint8)
    val, conf = reader.read_int(blank)
    assert val is None
    assert conf == 0.0

    frac, frac_conf = reader.read_fraction(blank)
    assert frac is None
    assert frac_conf == 0.0

    # Tiny speckle noise (< 4 px area / < 5 px height) should be ignored
    speckle = blank.copy()
    speckle[10:12, 15:17] = (255, 255, 255)
    speckle[20:21, 50:52] = (255, 255, 255)
    val_speckle, conf_speckle = reader.read_int(speckle)
    assert val_speckle is None
    assert conf_speckle == 0.0

    # Random high-frequency noise should fail confidence threshold
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, size=(30, 100, 3), dtype=np.uint8)
    val_noise, _ = reader.read_int(noise, min_confidence=0.65)
    assert val_noise is None


def test_digit_reader_from_directory_supports_non_ascii_paths(tmp_path: Path):
    template_dir = tmp_path / "模板_glyphs"
    template_dir.mkdir(parents=True)

    symbols = {str(d): f"{d}.png" for d in range(10)}
    symbols["/"] = "slash.png"

    for ch, filename in symbols.items():
        canvas = np.zeros((40, 40, 3), dtype=np.uint8)
        cv2.putText(
            canvas,
            ch,
            (8, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ok, encoded = cv2.imencode(".png", canvas)
        assert ok
        (template_dir / filename).write_bytes(encoded.tobytes())

    loaded = DigitTemplateReader.from_directory(template_dir)
    val, conf = loaded.read_int(_render_text_crop("739", font_scale=0.7))
    assert val == 739
    assert conf >= 0.70

    frac, frac_conf = loaded.read_fraction(_render_text_crop("28/30", font_scale=0.7))
    assert frac == (28, 30)
    assert frac_conf >= 0.70


# ---------------------------------------------------------------------------
# 2. HUDParser Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("upkeep_bgr", "expected_upkeep"),
    [
        ((30, 210, 30), UpkeepLevel.NONE),     # Green
        ((20, 210, 235), UpkeepLevel.LOW),     # Yellow
        ((25, 25, 230), UpkeepLevel.HIGH),     # Red
    ],
)
def test_hud_parser_parses_synthetic_1920x1080_frame(
    upkeep_bgr: tuple[int, int, int],
    expected_upkeep: UpkeepLevel,
):
    profile = load_hud_profile(PROJECT_ROOT / "profiles/classic_16x9.yaml")
    parser = HUDParser(profile=profile)

    frame = np.full((1080, 1920, 3), (12, 14, 16), dtype=np.uint8)
    _draw_roi_text(frame, profile.rois["gold"].to_pixels(1920, 1080), "485", (0, 215, 255))
    _draw_roi_text(frame, profile.rois["lumber"].to_pixels(1920, 1080), "210", (240, 240, 240))
    _draw_roi_text(frame, profile.rois["food"].to_pixels(1920, 1080), "36/40", (245, 245, 245))
    _draw_roi_text(frame, profile.rois["upkeep"].to_pixels(1920, 1080), "No Upkeep", upkeep_bgr, thickness=2)

    # Hero 1: 75% HP (green), 50% MP (blue)
    _draw_bar(frame, profile.rois["hero_1_hp"].to_pixels(1920, 1080), 0.75, (20, 220, 20))
    _draw_bar(frame, profile.rois["hero_1_mp"].to_pixels(1920, 1080), 0.50, (235, 110, 20))

    # Hero 2: 20% HP (red), 10% MP (blue)
    _draw_bar(frame, profile.rois["hero_2_hp"].to_pixels(1920, 1080), 0.20, (20, 20, 230))
    _draw_bar(frame, profile.rois["hero_2_mp"].to_pixels(1920, 1080), 0.10, (235, 110, 20))

    # Hero 3: empty (not trained yet)

    # Idle worker icon: bright saturated icon in idle_worker ROI
    ix1, iy1, ix2, iy2 = profile.rois["idle_worker"].to_pixels(1920, 1080)
    frame[iy1 + 8 : iy2 - 8, ix1 + 8 : ix2 - 8] = (20, 200, 240)

    result = parser.parse(frame)
    assert isinstance(result, HUDParseResult)
    state = result.state

    assert state.in_game is True
    assert state.gold == 485
    assert state.lumber == 210
    assert state.food_used == 36
    assert state.food_max == 40
    assert state.upkeep == expected_upkeep
    assert state.idle_worker is True

    assert len(state.heroes) == 2
    assert state.heroes[0].slot == 1
    assert state.heroes[0].hp_pct == pytest.approx(0.75, abs=0.05)
    assert state.heroes[0].mana_pct == pytest.approx(0.50, abs=0.05)
    assert state.heroes[0].alive is True

    assert state.heroes[1].slot == 2
    assert state.heroes[1].hp_pct == pytest.approx(0.20, abs=0.05)
    assert state.heroes[1].mana_pct == pytest.approx(0.10, abs=0.05)
    assert state.heroes[1].alive is True

    assert result.confidences["gold"] >= 0.70
    assert result.confidences["lumber"] >= 0.70
    assert result.confidences["food"] >= 0.70


def test_hud_parser_blank_frame_reports_not_in_game():
    profile = load_hud_profile(PROJECT_ROOT / "profiles/classic_16x9.yaml")
    parser = HUDParser(profile=profile)

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    result = parser.parse(blank)

    assert result.state.in_game is False
    assert result.state.gold is None
    assert result.state.lumber is None
    assert result.state.food_used is None
    assert result.state.food_max is None
    assert result.state.upkeep == UpkeepLevel.UNKNOWN
    assert result.state.idle_worker is False
    assert result.state.heroes == []


# ---------------------------------------------------------------------------
# 3. MinimapWatcher Tests
# ---------------------------------------------------------------------------


def test_minimap_watcher_camera_quadrants_enemy_blips_and_attack_ping():
    watcher = MinimapWatcher(own_base_quadrant="bottom_left")

    # Frame 1: white camera box in own_main (bottom-left), no enemy
    frame1 = np.full((256, 256, 3), (20, 35, 25), dtype=np.uint8)
    _draw_camera_trapezoid(frame1, 0.16, 0.84)

    res1 = watcher.analyze(frame1)
    assert isinstance(res1, MinimapAnalysis)
    assert res1.camera_quadrant == "own_main"
    assert res1.camera_pos is not None
    assert res1.camera_pos[0] == pytest.approx(0.16, abs=0.04)
    assert res1.camera_pos[1] == pytest.approx(0.84, abs=0.04)
    assert res1.events == []

    # Frame 2: same camera box + red enemy blip in own_main + flashing yellow attack ping in natural
    frame2 = frame1.copy()
    cv2.circle(frame2, (int(0.20 * 256), int(0.82 * 256)), 4, (10, 10, 240), -1)  # Red enemy blip
    cv2.circle(frame2, (int(0.32 * 256), int(0.68 * 256)), 6, (20, 245, 255), -1)  # Bright yellow ping flash

    res2 = watcher.analyze(frame2)
    assert res2.camera_quadrant == "own_main"
    kinds_and_quads = {(e.kind, e.quadrant) for e in res2.events}
    assert ("enemy_blip", "own_main") in kinds_and_quads
    assert ("attack_ping", "natural") in kinds_and_quads

    # Frame 3: move white camera trapezoid to enemy_half (top-right); moving camera box should NOT fire attack_ping
    frame3 = np.full((256, 256, 3), (20, 35, 25), dtype=np.uint8)
    _draw_camera_trapezoid(frame3, 0.84, 0.16)
    res3 = watcher.analyze(frame3)
    assert res3.camera_quadrant == "enemy_half"
    assert all(e.kind != "attack_ping" for e in res3.events)


def test_minimap_watcher_detects_creep_dot_presence_and_disappearance():
    map_profile = load_map_profile(PROJECT_ROOT / "maps/last_refuge.yaml")
    watcher = MinimapWatcher(own_base_quadrant="top_left", map_profile=map_profile)

    tier_bgr = {
        "green": (25, 225, 25),
        "orange": (15, 145, 250),
        "red": (15, 15, 235),
    }

    frame_all = np.full((256, 256, 3), (20, 30, 22), dtype=np.uint8)
    for camp in map_profile.camps:
        cx = int(round(camp.x * 256))
        cy = int(round(camp.y * 256))
        cv2.circle(frame_all, (cx, cy), 4, tier_bgr[camp.tier], -1)

    res_all = watcher.analyze(frame_all)
    assert len(res_all.camp_dot_visible) == len(map_profile.camps)
    assert all(res_all.camp_dot_visible.values())

    # Clear one green camp, one orange camp, and one red camp
    cleared_ids = {
        "own_main_green_trolls",
        "natural_goldmine_orange",
        "center_red_dragon_sw",
    }
    frame_partial = np.full((256, 256, 3), (20, 30, 22), dtype=np.uint8)
    for camp in map_profile.camps:
        if camp.camp_id in cleared_ids:
            continue
        cx = int(round(camp.x * 256))
        cy = int(round(camp.y * 256))
        cv2.circle(frame_partial, (cx, cy), 4, tier_bgr[camp.tier], -1)

    res_partial = watcher.analyze(frame_partial)
    for camp in map_profile.camps:
        expected = camp.camp_id not in cleared_ids
        assert res_partial.camp_dot_visible[camp.camp_id] is expected


# ---------------------------------------------------------------------------
# 4. ActivityClassifier Tests
# ---------------------------------------------------------------------------


def _make_viewport(width: int = 640, height: int = 360, fill: tuple[int, int, int] = (30, 40, 30)) -> np.ndarray:
    return np.full((height, width, 3), fill, dtype=np.uint8)


def test_activity_classifier_base_macro_mf_creeping_scouting_and_battle():
    clf = ActivityClassifier(auto_scout_cooldown_seconds=15.0)

    # 1. BASE_MACRO: quiet viewport + camera in own_main
    vp_quiet = _make_viewport()
    mm_home = MinimapAnalysis(camera_quadrant="own_main")
    obs_macro = clf.classify(vp_quiet, mm_home, elapsed_seconds=30.0, now=30.0)
    assert isinstance(obs_macro, ActivityObservation)
    assert obs_macro.activity == ActivityState.BASE_MACRO
    assert obs_macro.viewport_enemy_spotted is False
    assert obs_macro.should_auto_scout is False

    # 2. MF_CREEPING: friendly green + creep orange/yellow pixels in viewport
    vp_creep = _make_viewport()
    vp_creep[60:110, 100:180] = (20, 220, 20)     # Friendly green bars/units
    vp_creep[140:190, 260:340] = (15, 190, 245)   # Creep orange/yellow bars
    mm_center = MinimapAnalysis(camera_quadrant="center")
    obs_creep = clf.classify(vp_creep, mm_center, elapsed_seconds=60.0, now=60.0)
    assert obs_creep.activity == ActivityState.MF_CREEPING
    assert obs_creep.viewport_enemy_spotted is False
    assert obs_creep.should_auto_scout is False

    # 3. SCOUTING via enemy_half camera quadrant (no red yet) -> triggers auto-scout
    obs_scout_quad = clf.classify(vp_quiet, MinimapAnalysis(camera_quadrant="enemy_half"), elapsed_seconds=70.0, now=70.0)
    assert obs_scout_quad.activity == ActivityState.SCOUTING
    assert obs_scout_quad.should_auto_scout is True

    # 4. SCOUTING via red enemy spotted without high-motion battle (within 15s cooldown -> no auto-scout)
    vp_enemy_static = _make_viewport()
    vp_enemy_static[80:130, 200:280] = (10, 10, 240)  # Red enemy unit/bar
    # First frame settles prev_gray so next identical frame has 0 motion
    _ = clf.classify(vp_enemy_static, mm_center, elapsed_seconds=75.0, now=75.0)
    obs_scout_red = clf.classify(vp_enemy_static, mm_center, elapsed_seconds=76.0, now=76.0)
    assert obs_scout_red.activity == ActivityState.SCOUTING
    assert obs_scout_red.viewport_enemy_spotted is True
    assert obs_scout_red.motion_score == pytest.approx(0.0, abs=1e-4)
    assert obs_scout_red.should_auto_scout is False  # Still inside 15s cooldown since now=70.0

    # 5. IN_BATTLE: red + friendly + strong motion, after cooldown expires (now=90.0 >= 70.0 + 15.0)
    vp_battle = _make_viewport(fill=(170, 170, 170))  # Large frame diff vs dark vp_enemy_static
    vp_battle[40:100, 60:140] = (10, 10, 240)        # Enemy red
    vp_battle[150:210, 300:380] = (20, 220, 20)      # Friendly green
    obs_battle = clf.classify(vp_battle, mm_center, elapsed_seconds=90.0, now=90.0)
    assert obs_battle.activity == ActivityState.IN_BATTLE
    assert obs_battle.viewport_enemy_spotted is True
    assert obs_battle.motion_score >= 0.04
    assert obs_battle.should_auto_scout is True


def test_activity_classifier_early_minimap_threat_auto_scout_trigger_and_cooldown():
    clf = ActivityClassifier(auto_scout_cooldown_seconds=15.0)
    vp_quiet = _make_viewport()

    early_threat = MinimapAnalysis(
        camera_quadrant="own_main",
        events=[MinimapEvent(kind="enemy_blip", quadrant="own_main", x=0.15, y=0.85)],
    )
    # Before 180s -> triggers auto-scout
    obs1 = clf.classify(vp_quiet, early_threat, elapsed_seconds=120.0, now=120.0)
    assert obs1.should_auto_scout is True

    # 10s later -> still on 15s cooldown
    obs2 = clf.classify(vp_quiet, early_threat, elapsed_seconds=130.0, now=130.0)
    assert obs2.should_auto_scout is False

    # 16s later (still < 180s) -> cooldown expired, fires again
    obs3 = clf.classify(vp_quiet, early_threat, elapsed_seconds=136.0, now=136.0)
    assert obs3.should_auto_scout is True

    # After 180s -> early minimap threat no longer triggers auto-scout by itself
    obs4 = clf.classify(vp_quiet, early_threat, elapsed_seconds=200.0, now=200.0)
    assert obs4.should_auto_scout is False


# ---------------------------------------------------------------------------
# 5. StateSmoother Tests
# ---------------------------------------------------------------------------


def test_state_smoother_filters_numeric_glitch_none_and_categorical_flicker():
    smoother = StateSmoother(window=3)

    hero = HeroState(slot=1, hp_pct=0.8, mana_pct=0.6, alive=True)
    event = MinimapEvent(kind="enemy_blip", quadrant="own_main", x=0.2, y=0.8)
    camp = CreepCampState(camp_id="own_main_green_trolls", tier="green", quadrant="own_main", status=CampStatus.ALIVE)

    s1 = GameState(
        in_game=True,
        gold=500,
        lumber=180,
        food_used=30,
        food_max=40,
        upkeep=UpkeepLevel.NONE,
        activity=ActivityState.BASE_MACRO,
        idle_worker=False,
        heroes=[hero],
        camera_quadrant="own_main",
    )
    out1 = smoother.update(s1)
    assert out1.gold == 500
    assert out1.in_game is True

    # Frame 2: single-frame gold glitch (9999) + transient in_game=False flicker
    s2 = GameState(
        in_game=False,
        gold=9999,
        lumber=185,
        food_used=30,
        food_max=40,
        upkeep=UpkeepLevel.NONE,
        activity=ActivityState.BASE_MACRO,
        idle_worker=True,
        heroes=[hero],
        minimap_events=[event],
        camps={camp.camp_id: camp},
        camera_quadrant="natural",
        viewport_enemy_spotted=True,
    )
    _ = smoother.update(s2)

    # Frame 3: back to normal gold=510, in_game=True; window has [500, 9999, 510] -> median 510
    s3 = GameState(
        in_game=True,
        gold=510,
        lumber=190,
        food_used=32,
        food_max=40,
        upkeep=UpkeepLevel.NONE,
        activity=ActivityState.MF_CREEPING,
        idle_worker=False,
        heroes=[hero],
        minimap_events=[event],
        camps={camp.camp_id: camp},
        camera_quadrant="center",
        viewport_enemy_spotted=True,
    )
    out3 = smoother.update(s3)
    assert out3.gold == 510
    assert out3.lumber == 185
    assert out3.food_used == 30
    assert out3.in_game is True
    assert out3.idle_worker is False
    # Passthrough fields from latest frame
    assert out3.heroes == [hero]
    assert out3.minimap_events == [event]
    assert out3.camps == {camp.camp_id: camp}
    assert out3.camera_quadrant == "center"
    assert out3.viewport_enemy_spotted is True

    # Frame 4: OCR returns None for gold/lumber/food + transient in_game=False flicker
    # Window for in_game is [False, True, False]? Wait: let's test pure single-frame flicker cleanly!
    smoother2 = StateSmoother(window=3)
    smoother2.update(GameState(in_game=True, gold=400, lumber=100, food_used=24, food_max=30))
    smoother2.update(GameState(in_game=True, gold=410, lumber=110, food_used=24, food_max=30))
    out_flicker = smoother2.update(GameState(in_game=False, gold=None, lumber=None, food_used=None, food_max=None))
    assert out_flicker.in_game is True
    assert out_flicker.gold == 405
    assert out_flicker.lumber == 105
    assert out_flicker.food_used == 24
    assert out_flicker.food_max == 30

    # Even if an entire window has None, last valid numeric value is preserved
    smoother2.update(GameState(in_game=True, gold=None, lumber=None, food_used=None, food_max=None))
    out_all_none = smoother2.update(GameState(in_game=True, gold=None, lumber=None, food_used=None, food_max=None))
    assert out_all_none.gold == 410
    assert out_all_none.lumber == 110
    assert out_all_none.food_used == 24
    assert out_all_none.food_max == 30


def test_state_smoother_tie_breaks_toward_latest_and_reset():
    smoother = StateSmoother(window=2)
    smoother.update(GameState(in_game=True, gold=200, activity=ActivityState.BASE_MACRO, upkeep=UpkeepLevel.NONE))
    tied = smoother.update(GameState(in_game=False, gold=300, activity=ActivityState.SCOUTING, upkeep=UpkeepLevel.LOW))
    assert tied.in_game is False
    assert tied.activity == ActivityState.SCOUTING
    assert tied.upkeep == UpkeepLevel.LOW
    assert tied.gold == 250

    smoother.reset()
    after_reset = smoother.update(GameState(in_game=False, gold=None))
    assert after_reset.gold is None
    assert after_reset.in_game is False


def test_state_smoother_rejects_invalid_window():
    with pytest.raises(ValueError):
        StateSmoother(window=0)


def test_digit_reader_edge_cases_and_cross_scale_digits(tmp_path: Path):
    reader = DigitTemplateReader.from_opencv_font(font_scale=0.65, thickness=1)

    # All single digits 0-9 across multiple scales
    for scale in (0.55, 0.65, 0.75):
        for digit in range(10):
            val, conf = reader.read_int(_render_text_crop(str(digit), font_scale=scale))
            assert val == digit
            assert conf >= 0.65

    # Malformed fractions return None
    bad_no_slash, _ = reader.read_fraction(_render_text_crop("3640"))
    assert bad_no_slash is None
    bad_two_slashes, _ = reader.read_fraction(_render_text_crop("3/4/5"))
    assert bad_two_slashes is None

    # Solid non-digit white block rejected
    block = np.zeros((30, 100, 3), dtype=np.uint8)
    block[5:25, 20:40] = 255
    val_block, _ = reader.read_int(block)
    assert val_block is None

    # Missing directory or missing template files raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        DigitTemplateReader.from_directory(tmp_path / "does_not_exist")
    empty_dir = tmp_path / "empty_templates"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        DigitTemplateReader.from_directory(empty_dir)


def test_minimap_watcher_all_four_corners_and_center():
    for corner, own_pt, opp_pt in (
        ("bottom_left", (0.12, 0.88), (0.88, 0.12)),
        ("top_right", (0.88, 0.12), (0.12, 0.88)),
        ("top_left", (0.12, 0.12), (0.88, 0.88)),
        ("bottom_right", (0.88, 0.88), (0.12, 0.12)),
    ):
        watcher = MinimapWatcher(own_base_quadrant=corner)
        assert watcher.quadrant_for(*own_pt) == "own_main"
        assert watcher.quadrant_for(*opp_pt) == "enemy_half"
        assert watcher.quadrant_for(0.50, 0.50) == "center"

    with pytest.raises(ValueError):
        MinimapWatcher(own_base_quadrant="invalid_corner")  # type: ignore[arg-type]


def test_activity_classifier_unknown_and_natural_threat():
    clf = ActivityClassifier(auto_scout_cooldown_seconds=15.0)
    vp_quiet = _make_viewport()

    # Quiet viewport in center -> UNKNOWN, no auto-scout
    obs_unknown = clf.classify(vp_quiet, MinimapAnalysis(camera_quadrant="center"), elapsed_seconds=40.0)
    assert obs_unknown.activity == ActivityState.UNKNOWN
    assert obs_unknown.should_auto_scout is False

    # Enemy blip in center (<180s) does NOT trigger early home-threat auto-scout
    center_blip = MinimapAnalysis(
        camera_quadrant="center",
        events=[MinimapEvent(kind="enemy_blip", quadrant="center", x=0.5, y=0.5)],
    )
    obs_center = clf.classify(vp_quiet, center_blip, elapsed_seconds=50.0)
    assert obs_center.should_auto_scout is False

    # Enemy blip in natural (<180s) DOES trigger early home-threat auto-scout (using default now=elapsed_seconds)
    nat_blip = MinimapAnalysis(
        camera_quadrant="natural",
        events=[MinimapEvent(kind="enemy_blip", quadrant="natural", x=0.32, y=0.68)],
    )
    obs_nat = clf.classify(vp_quiet, nat_blip, elapsed_seconds=60.0)
    assert obs_nat.activity == ActivityState.BASE_MACRO
    assert obs_nat.should_auto_scout is True


# ---------------------------------------------------------------------------
# 6. Hardening & Edge-Case Tests
# ---------------------------------------------------------------------------


def test_empty_and_single_channel_frames_safe_across_all_perception_modules():
    profile = load_hud_profile(PROJECT_ROOT / "profiles/classic_16x9.yaml")
    parser = HUDParser(profile=profile)
    watcher = MinimapWatcher(own_base_quadrant="bottom_left")
    clf = ActivityClassifier()
    reader = DigitTemplateReader.from_opencv_font()

    empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
    one_ch_frame = np.full((32, 32, 1), 180, dtype=np.uint8)

    for bad_frame in (empty_frame, one_ch_frame):
        hud_res = parser.parse(bad_frame)
        assert hud_res.state.in_game is False
        assert hud_res.state.gold is None
        assert hud_res.state.heroes == []

        mm_res = watcher.analyze(bad_frame)
        assert mm_res.camera_pos is None
        assert mm_res.camera_quadrant is None
        assert mm_res.events == []

        act_res = clf.classify(bad_frame, MinimapAnalysis(), elapsed_seconds=10.0)
        assert act_res.activity == ActivityState.UNKNOWN
        assert act_res.viewport_enemy_spotted is False
        assert act_res.motion_score == 0.0

    assert reader.read_int(empty_frame) == (None, 0.0)
    assert reader.read_fraction(empty_frame) == (None, 0.0)
    val_1ch, _ = reader.read_int(one_ch_frame)
    assert val_1ch is None

    # 1-channel and 2-channel (gray + alpha) digit crops work cleanly
    gray_digit = np.zeros((32, 64, 1), dtype=np.uint8)
    cv2.putText(gray_digit[:, :, 0], "5", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 255, 1, cv2.LINE_AA)
    val_gray, conf_gray = reader.read_int(gray_digit)
    assert val_gray == 5
    assert conf_gray >= 0.70

    gray_alpha = np.zeros((32, 64, 2), dtype=np.uint8)
    gray_alpha[:, :, 0] = 255  # Transparent white background (alpha=0)
    glyph_layer = np.zeros((32, 64), dtype=np.uint8)
    cv2.putText(glyph_layer, "7", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 255, 1, cv2.LINE_AA)
    gray_alpha[:, :, 1] = glyph_layer  # Only glyph pixels are opaque
    val_ga, conf_ga = reader.read_int(gray_alpha)
    assert val_ga == 7
    assert conf_ga >= 0.70


def test_digit_reader_bgra_transparent_white_png_and_corrupt_png(tmp_path: Path):
    reader = DigitTemplateReader.from_opencv_font(font_scale=0.65, thickness=1)

    # 4-channel BGRA transparent-white PNG: background=(255,255,255,0), glyph=(255,255,255,255)
    bgra = np.zeros((32, 120, 4), dtype=np.uint8)
    bgra[:, :, :3] = 255  # All white RGB, alpha=0
    alpha = np.zeros((32, 120), dtype=np.uint8)
    cv2.putText(alpha, "485", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 255, 1, cv2.LINE_AA)
    bgra[:, :, 3] = alpha

    ok, encoded = cv2.imencode(".png", bgra)
    assert ok
    decoded = cv2.imdecode(np.frombuffer(encoded.tobytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None and decoded.shape[2] == 4

    val, conf = reader.read_int(decoded)
    assert val == 485
    assert conf >= 0.75

    # Corrupt PNG inside template directory raises ValueError
    corrupt_dir = tmp_path / "corrupt_templates"
    corrupt_dir.mkdir()
    for ch in "0123456789":
        (corrupt_dir / f"{ch}.png").write_bytes(b"not-a-valid-png")
    (corrupt_dir / "slash.png").write_bytes(b"not-a-valid-png")

    with pytest.raises(ValueError, match="Failed to decode"):
        DigitTemplateReader.from_directory(corrupt_dir)


def test_digit_reader_zero_variance_template_validation_and_busy_noise_rejection():
    reader = DigitTemplateReader.from_opencv_font()

    # templates property is read-only
    with pytest.raises(TypeError):
        reader.templates["0"] = np.zeros((24, 16), dtype=np.float32)  # type: ignore[index]

    # Wrong template shape raises ValueError
    with pytest.raises(ValueError, match="must have shape"):
        DigitTemplateReader(templates={"0": np.zeros((10, 10), dtype=np.float32)})

    # Zero-variance / constant glyph returns 0.0 cleanly without warnings
    assert reader._match_glyph(np.zeros((24, 16), dtype=np.float32), ("0", "1")) == ("", 0.0)
    assert reader._match_glyph(np.ones((24, 16), dtype=np.float32), ("0", "1")) == ("", 0.0)

    # Constant template in custom reader safely yields no match
    const_reader = DigitTemplateReader(templates={"0": np.ones((24, 16), dtype=np.float32)})
    val_const, conf_const = const_reader.read_int(_render_text_crop("0"))
    assert val_const is None
    assert conf_const == 0.0

    # Busy 25-blob noise crop is rejected immediately (>10 components)
    busy = np.zeros((40, 260, 3), dtype=np.uint8)
    for idx in range(25):
        x = 4 + idx * 10
        busy[10:22, x : x + 4] = (255, 255, 255)
    assert reader._extract_glyphs(busy) == []
    assert reader.read_int(busy) == (None, 0.0)
    assert reader.read_fraction(busy) == (None, 0.0)


def test_consecutive_frame_shape_mismatch_minimap_and_activity():
    watcher = MinimapWatcher(own_base_quadrant="bottom_left")
    mm_small = np.full((128, 128, 3), (20, 35, 25), dtype=np.uint8)
    _draw_camera_trapezoid(mm_small, 0.16, 0.84, box_w=20, box_h=14)
    res_small = watcher.analyze(mm_small)
    assert res_small.camera_quadrant == "own_main"

    mm_large = np.full((256, 256, 3), (20, 35, 25), dtype=np.uint8)
    _draw_camera_trapezoid(mm_large, 0.84, 0.16)
    res_large = watcher.analyze(mm_large)
    assert res_large.camera_quadrant == "enemy_half"
    assert all(e.kind != "attack_ping" for e in res_large.events)

    clf = ActivityClassifier()
    vp_small = _make_viewport(width=640, height=360, fill=(30, 40, 30))
    vp_hd = _make_viewport(width=1920, height=1080, fill=(120, 120, 120))
    obs1 = clf.classify(vp_small, MinimapAnalysis(camera_quadrant="own_main"), elapsed_seconds=10.0)
    obs2 = clf.classify(vp_hd, MinimapAnalysis(camera_quadrant="own_main"), elapsed_seconds=11.0)
    assert obs1.motion_score == 0.0
    assert obs2.motion_score > 0.0


def test_minimap_watcher_suppresses_red_creep_camps_but_keeps_real_enemy_blips():
    map_profile = load_map_profile(PROJECT_ROOT / "maps/last_refuge.yaml")
    watcher = MinimapWatcher(own_base_quadrant="top_left", map_profile=map_profile)

    tier_bgr = {
        "green": (25, 225, 25),
        "orange": (15, 145, 250),
        "red": (15, 15, 235),
    }
    frame_camps = np.full((256, 256, 3), (20, 30, 22), dtype=np.uint8)
    for camp in map_profile.camps:
        cx = int(round(camp.x * 256))
        cy = int(round(camp.y * 256))
        cv2.circle(frame_camps, (cx, cy), 4, tier_bgr[camp.tier], -1)

    res_camps = watcher.analyze(frame_camps)
    assert res_camps.camp_dot_visible["center_red_dragon_sw"] is True
    assert res_camps.camp_dot_visible["center_red_dragon_ne"] is True
    assert [e for e in res_camps.events if e.kind == "enemy_blip"] == []

    # Add an actual enemy red dot well outside all red camp radii
    frame_with_enemy = frame_camps.copy()
    cv2.circle(frame_with_enemy, (int(0.10 * 256), int(0.10 * 256)), 4, (10, 10, 240), -1)
    res_enemy = watcher.analyze(frame_with_enemy)
    enemy_blips = [e for e in res_enemy.events if e.kind == "enemy_blip"]
    assert len(enemy_blips) == 1
    assert enemy_blips[0].quadrant == "own_main"


def test_minimap_and_activity_reset_clock_restart_and_negative_cooldown():
    with pytest.raises(ValueError):
        ActivityClassifier(auto_scout_cooldown_seconds=-0.5)

    # MinimapWatcher.reset() clears temporal diff history so next bright flash isn't falsely flagged
    watcher = MinimapWatcher(own_base_quadrant="bottom_left")
    dark = np.full((256, 256, 3), (20, 35, 25), dtype=np.uint8)
    watcher.analyze(dark)
    watcher.reset()

    flash = dark.copy()
    cv2.circle(flash, (int(0.32 * 256), int(0.68 * 256)), 6, (20, 245, 255), -1)
    res_after_reset = watcher.analyze(flash)
    assert all(e.kind != "attack_ping" for e in res_after_reset.events)

    # ActivityClassifier.reset() clears motion history and auto-scout cooldown
    clf = ActivityClassifier(auto_scout_cooldown_seconds=15.0)
    enemy_mm = MinimapAnalysis(camera_quadrant="enemy_half")
    vp_bright = _make_viewport(fill=(200, 200, 200))
    vp_dark = _make_viewport(fill=(20, 20, 20))

    obs1 = clf.classify(vp_bright, enemy_mm, elapsed_seconds=100.0, now=100.0)
    assert obs1.should_auto_scout is True
    obs2 = clf.classify(vp_dark, enemy_mm, elapsed_seconds=105.0, now=105.0)
    assert obs2.should_auto_scout is False
    assert obs2.motion_score > 0.1

    clf.reset()
    obs_reset = clf.classify(vp_bright, enemy_mm, elapsed_seconds=105.0, now=105.0)
    assert obs_reset.motion_score == 0.0
    assert obs_reset.should_auto_scout is True

    # Clock restart (new match timestamp < previous auto-scout timestamp) must not suppress auto-scout
    obs_restarted = clf.classify(vp_bright, enemy_mm, elapsed_seconds=5.0, now=5.0)
    assert obs_restarted.should_auto_scout is True


def test_hud_parser_dead_hero_state_and_upkeep_hue_boundary():
    profile = load_hud_profile(PROJECT_ROOT / "profiles/classic_16x9.yaml")
    parser = HUDParser(profile=profile)

    frame = np.full((1080, 1920, 3), (12, 14, 16), dtype=np.uint8)
    # Hero 1 is dead: 0% HP bar, 60% mana bar
    _draw_bar(frame, profile.rois["hero_1_hp"].to_pixels(1920, 1080), 0.0, (20, 220, 20))
    _draw_bar(frame, profile.rois["hero_1_mp"].to_pixels(1920, 1080), 0.60, (235, 110, 20))

    result = parser.parse(frame)
    assert len(result.state.heroes) == 1
    dead_hero = result.state.heroes[0]
    assert dead_hero.slot == 1
    assert dead_hero.hp_pct == 0.0
    assert dead_hero.mana_pct == pytest.approx(0.60, abs=0.05)
    assert dead_hero.alive is False

    # Closed upkeep hue boundary: HSV hue 14 -> HIGH (red), hue 16 -> LOW (yellow)
    hsv_red_edge = np.full((20, 40, 3), (14, 220, 220), dtype=np.uint8)
    bgr_red_edge = cv2.cvtColor(hsv_red_edge, cv2.COLOR_HSV2BGR)
    level_red, _ = HUDParser._parse_upkeep(bgr_red_edge)
    assert level_red == UpkeepLevel.HIGH

    hsv_yellow_edge = np.full((20, 40, 3), (16, 220, 220), dtype=np.uint8)
    bgr_yellow_edge = cv2.cvtColor(hsv_yellow_edge, cv2.COLOR_HSV2BGR)
    level_yellow, _ = HUDParser._parse_upkeep(bgr_yellow_edge)
    assert level_yellow == UpkeepLevel.LOW
