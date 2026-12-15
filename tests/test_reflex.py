from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from war3_solo_coach.brain import ReflexEngine
from war3_solo_coach.capture import load_map_profile
from war3_solo_coach.perception.minimap import MinimapAnalysis
from war3_solo_coach.state import (
    ActivityState,
    AlertPriority,
    CampStatus,
    GameState,
    HeroState,
    MatchTracker,
    MinimapEvent,
    OpponentPosture,
    PlaybookCheckpoint,
    RacePlaybook,
    UpkeepLevel,
    load_playbook,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Playbook loading & posture-aware checkpoint filtering
# ---------------------------------------------------------------------------


def test_load_real_playbooks_and_verified_patch_203_constants() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    ud = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml")

    assert ne.race == "night_elf"
    assert ne.lumber_rate_per_worker == pytest.approx(40.0)
    assert ne.min_lumber_rate_pre_t3 == pytest.approx(175.0)
    assert ne.hold_supply_on_fast_tech_food_max == 40
    assert ne.hold_supply_window_s == (165.0, 340.0)
    assert ne.matchup_hint("orc")
    assert ne.matchup_hint("HUMAN")
    assert ne.matchup_hint("undead")
    assert ne.matchup_hint("night_elf")
    assert ne.matchup_hint(None) == ""
    assert ne.matchup_hint("random_unknown") == ""

    assert ud.race == "undead"
    assert ud.lumber_rate_per_worker == pytest.approx(60.0)
    assert ud.min_lumber_rate_pre_t3 == pytest.approx(110.0)
    assert ud.hold_supply_on_fast_tech_food_max is None
    assert ud.matchup_hint("human")
    assert ud.matchup_hint("orc")
    assert ud.matchup_hint("night_elf")
    assert ud.matchup_hint("undead")


def test_ne_early_shop_checkpoint_respects_posture_filtering() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    early_shop_cp = next(cp for cp in ne.checkpoints if cp.id == "ne_early_shop")
    assert early_shop_cp.skip_postures is not None
    assert OpponentPosture.FAST_TECH in early_shop_cp.skip_postures

    t = early_shop_cp.trigger_seconds + 5.0

    # Fires on unknown and early_pressure
    for posture in (OpponentPosture.UNKNOWN, OpponentPosture.EARLY_PRESSURE):
        state = GameState(in_game=True, elapsed_seconds=t, opponent_posture=posture)
        due_ids = [cp.id for cp in ne.due_checkpoints(state, set())]
        assert "ne_early_shop" in due_ids

    # Skipped on fast_tech
    fast_tech_state = GameState(
        in_game=True,
        elapsed_seconds=t,
        opponent_posture=OpponentPosture.FAST_TECH,
    )
    due_fast_tech = [cp.id for cp in ne.due_checkpoints(fast_tech_state, set())]
    assert "ne_early_shop" not in due_fast_tech

    # Postures-restricted checkpoint (ne_fast_tech_shop) fires ONLY on fast_tech
    ft_shop_cp = next(cp for cp in ne.checkpoints if cp.id == "ne_fast_tech_shop")
    t_ft = ft_shop_cp.trigger_seconds + 5.0
    due_on_ft = [
        cp.id
        for cp in ne.due_checkpoints(
            GameState(in_game=True, elapsed_seconds=t_ft, opponent_posture=OpponentPosture.FAST_TECH),
            set(),
        )
    ]
    due_on_pressure = [
        cp.id
        for cp in ne.due_checkpoints(
            GameState(in_game=True, elapsed_seconds=t_ft, opponent_posture=OpponentPosture.EARLY_PRESSURE),
            set(),
        )
    ]
    assert "ne_fast_tech_shop" in due_on_ft
    assert "ne_fast_tech_shop" not in due_on_pressure


def test_load_playbook_rejects_empty_non_mapping_and_invalid_schema(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_playbook(empty_file)

    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_playbook(list_file)

    with pytest.raises(ValidationError):
        PlaybookCheckpoint(
            id="bad_food",
            trigger_seconds=10.0,
            min_food=40,
            max_food=20,
            text_en="bad",
            text_zh="错",
        )

    with pytest.raises(ValidationError):
        RacePlaybook(
            race="night_elf",
            name="Dupes",
            supply_building_en="Moon Well",
            supply_building_zh="月亮井",
            lumber_worker_en="Wisp",
            lumber_worker_zh="小精灵",
            lumber_rate_per_worker=40.0,
            min_lumber_rate_pre_t3=175.0,
            strategist_summary="summary",
            extra_field="forbidden",  # type: ignore[call-arg]
        )


def test_playbook_due_checkpoints_food_bounds_and_fired_dedup() -> None:
    pb = RacePlaybook(
        race="undead",
        name="Food Gate Test",
        supply_building_en="Ziggurat",
        supply_building_zh="通灵塔",
        lumber_worker_en="Ghoul",
        lumber_worker_zh="食尸鬼",
        lumber_rate_per_worker=60.0,
        min_lumber_rate_pre_t3=110.0,
        strategist_summary="summary",
        checkpoints=[
            PlaybookCheckpoint(
                id="food_gated",
                trigger_seconds=100.0,
                window_seconds=20.0,
                min_food=20,
                max_food=40,
                text_en="Check food window",
                text_zh="检查人口区间",
            )
        ],
    )

    # Below min_food or None -> not due
    assert pb.due_checkpoints(GameState(in_game=True, elapsed_seconds=105.0, food_used=None), set()) == []
    assert pb.due_checkpoints(GameState(in_game=True, elapsed_seconds=105.0, food_used=18), set()) == []
    assert pb.due_checkpoints(GameState(in_game=True, elapsed_seconds=105.0, food_used=42), set()) == []

    # In bounds -> due
    in_bounds = GameState(in_game=True, elapsed_seconds=105.0, food_used=30)
    assert [cp.id for cp in pb.due_checkpoints(in_bounds, set())] == ["food_gated"]
    # Already fired -> skipped
    assert pb.due_checkpoints(in_bounds, {"food_gated"}) == []
    # Outside time window -> skipped
    assert pb.due_checkpoints(GameState(in_game=True, elapsed_seconds=125.0, food_used=30), set()) == []


# ---------------------------------------------------------------------------
# MatchTracker tests
# ---------------------------------------------------------------------------


def test_tracker_rolling_lumber_rate_ignores_spending_and_distinguishes_4_vs_6_wisps() -> None:
    tracker = MatchTracker(player_race="night_elf", lumber_window_seconds=40.0)

    # Before 15s of lumber observations -> None
    s0 = tracker.update(GameState(in_game=True, gold=200, lumber=100, food_used=20, food_max=30), now=100.0)
    assert s0.lumber_rate_per_min is None
    s1 = tracker.update(GameState(in_game=True, gold=200, lumber=120, food_used=20, food_max=30), now=107.5)
    assert s1.lumber_rate_per_min is None

    # 4 Wisps = +20 lumber every 7.5s = 160 lumber/min; include a 100-lumber spend at t=22.5
    lumber = 120
    t = 107.5
    # t=115.0 (+20 -> 140) -> span=15.0s -> 40 * 60 / 15 = 160.0
    t += 7.5
    lumber += 20
    s_15 = tracker.update(GameState(in_game=True, gold=200, lumber=lumber), now=t)
    assert s_15.lumber_rate_per_min == pytest.approx(160.0, abs=1.0)

    # Spending drop of 100 lumber at t=118.0 must NOT reduce lumber rate
    s_spend = tracker.update(GameState(in_game=True, gold=100, lumber=lumber - 100), now=118.0)
    lumber -= 100
    assert s_spend.lumber_rate_per_min is not None
    assert s_spend.lumber_rate_per_min == pytest.approx(40.0 * 60.0 / 18.0, abs=1.0)

    # Continue 4 Wisps harvest at t=122.5 (+20) and t=130.0 (+20) -> 80 lumber in 30s = 160/min
    lumber += 20
    tracker.update(GameState(in_game=True, gold=150, lumber=lumber), now=122.5)
    lumber += 20
    s_4w = tracker.update(GameState(in_game=True, gold=150, lumber=lumber), now=130.0)
    assert s_4w.lumber_rate_per_min == pytest.approx(160.0, abs=1.0)

    # Ramp up to 6 Wisps = +30 lumber every 7.5s = 240 lumber/min for > 40s window
    t = 130.0
    for _ in range(7):
        t += 7.5
        lumber += 30
        s_6w = tracker.update(GameState(in_game=True, gold=150, lumber=lumber), now=t)

    assert s_6w.lumber_rate_per_min == pytest.approx(240.0, abs=1.0)


def test_tracker_unspent_food_drops_detects_unit_death_but_ignores_building_morph() -> None:
    tracker = MatchTracker(player_race="night_elf")

    tracker.update(GameState(in_game=True, gold=300, lumber=200, food_used=25, food_max=30), now=0.0)

    # Wisp morphs into Moon Well (180g / 40w spent, food_used 25 -> 24) => NOT an unspent drop
    s_morph = tracker.update(GameState(in_game=True, gold=120, lumber=160, food_used=24, food_max=30), now=2.0)
    assert s_morph.unspent_food_drops == 0

    # Wisp morphs into Ancient of Wonders (60g / 30w spent, gold_spent >= 40) => NOT an unspent drop
    s_shop = tracker.update(GameState(in_game=True, gold=60, lumber=130, food_used=23, food_max=30), now=4.0)
    assert s_shop.unspent_food_drops == 0

    # 2 Wisps die to harass (0g / 0w spent, food_used 23 -> 21) => +2 unspent_food_drops
    s_death = tracker.update(GameState(in_game=True, gold=80, lumber=140, food_used=21, food_max=30), now=6.0)
    assert s_death.unspent_food_drops == 2


def test_tracker_floating_gold_accumulates_normally_and_exempts_upkeep_banking() -> None:
    tracker = MatchTracker(player_race="night_elf")

    # Early/mid floating gold at 34/40 with 600g accumulates over 12s+
    tracker.update(
        GameState(in_game=True, gold=600, food_used=34, food_max=40, upkeep=UpkeepLevel.NONE),
        now=100.0,
    )
    s1 = tracker.update(
        GameState(in_game=True, gold=620, food_used=34, food_max=40, upkeep=UpkeepLevel.NONE),
        now=107.0,
    )
    assert s1.floating_gold_seconds == pytest.approx(7.0)

    s2 = tracker.update(
        GameState(in_game=True, gold=650, food_used=34, food_max=40, upkeep=UpkeepLevel.NONE),
        now=114.0,
    )
    assert s2.floating_gold_seconds == pytest.approx(14.0)

    # Spend below threshold -> resets to 0
    s_spent = tracker.update(
        GameState(in_game=True, gold=350, food_used=36, food_max=40, upkeep=UpkeepLevel.NONE),
        now=116.0,
    )
    assert s_spent.floating_gold_seconds == pytest.approx(0.0)

    # Intentional upkeep banking at 49/50 with UpkeepLevel.NONE -> MUST NOT accumulate
    tracker.update(
        GameState(in_game=True, gold=650, food_used=49, food_max=50, upkeep=UpkeepLevel.NONE),
        now=400.0,
    )
    s_bank = tracker.update(
        GameState(in_game=True, gold=720, food_used=49, food_max=50, upkeep=UpkeepLevel.NONE),
        now=420.0,
    )
    assert s_bank.floating_gold_seconds == pytest.approx(0.0)

    # Late game (>= 600s elapsed): threshold rises to 750g (650g does not accumulate, 800g does)
    tracker.update(
        GameState(in_game=True, gold=650, food_used=55, food_max=60, upkeep=UpkeepLevel.LOW),
        now=710.0,
    )
    s_late_ok = tracker.update(
        GameState(in_game=True, gold=700, food_used=55, food_max=60, upkeep=UpkeepLevel.LOW),
        now=725.0,
    )
    assert s_late_ok.floating_gold_seconds == pytest.approx(0.0)

    s_late_float = tracker.update(
        GameState(in_game=True, gold=800, food_used=55, food_max=60, upkeep=UpkeepLevel.LOW),
        now=740.0,
    )
    assert s_late_float.floating_gold_seconds == pytest.approx(15.0)


def test_tracker_creep_camp_transitions_cleared_by_me_vs_enemy() -> None:
    map_profile = load_map_profile(REPO_ROOT / "maps" / "echo_isles.yaml")
    tracker = MatchTracker(player_race="night_elf", map_profile=map_profile)

    assert tracker.camps["own_main_green_gnolls"].status == CampStatus.ALIVE
    assert tracker.camps["enemy_main_green_gnolls"].status == CampStatus.ALIVE

    # Tick 1: both camps visible
    s1 = tracker.update(
        GameState(in_game=True, activity=ActivityState.BASE_MACRO),
        now=10.0,
        minimap_analysis=MinimapAnalysis(
            camera_quadrant="own_main",
            camp_dot_visible={
                "own_main_green_gnolls": True,
                "enemy_main_green_gnolls": True,
            },
        ),
    )
    assert s1.camps["own_main_green_gnolls"].status == CampStatus.ALIVE
    assert s1.camps["enemy_main_green_gnolls"].status == CampStatus.ALIVE

    # Tick 2: own_main camp disappears during MF_CREEPING -> CLEARED_BY_ME
    s2 = tracker.update(
        GameState(in_game=True, activity=ActivityState.MF_CREEPING),
        now=95.0,
        minimap_analysis=MinimapAnalysis(
            camera_quadrant="own_main",
            camp_dot_visible={
                "own_main_green_gnolls": False,
                "enemy_main_green_gnolls": True,
            },
        ),
    )
    assert s2.camps["own_main_green_gnolls"].status == CampStatus.CLEARED_BY_ME
    assert s2.camps["enemy_main_green_gnolls"].status == CampStatus.ALIVE

    # Tick 3: enemy camp disappears while we are at BASE_MACRO in own_main -> CLEARED_BY_ENEMY
    s3 = tracker.update(
        GameState(in_game=True, activity=ActivityState.BASE_MACRO),
        now=120.0,
        minimap_analysis=MinimapAnalysis(
            camera_quadrant="own_main",
            camp_dot_visible={
                "own_main_green_gnolls": False,
                "enemy_main_green_gnolls": False,
            },
        ),
    )
    assert s3.camps["own_main_green_gnolls"].status == CampStatus.CLEARED_BY_ME
    assert s3.camps["enemy_main_green_gnolls"].status == CampStatus.CLEARED_BY_ENEMY


def test_tracker_off_game_brief_pause_keeps_match_and_long_off_game_resets() -> None:
    map_profile = load_map_profile(REPO_ROOT / "maps" / "echo_isles.yaml")
    tracker = MatchTracker(player_race="night_elf", map_profile=map_profile, off_game_reset_seconds=10.0)
    tracker.set_opponent_posture(OpponentPosture.FAST_TECH)
    tracker.set_enemy_race("undead")

    tracker.update(GameState(in_game=True, gold=600, lumber=100, food_used=20, food_max=30), now=100.0)
    s_mid = tracker.update(GameState(in_game=True, gold=600, lumber=140, food_used=19, food_max=30), now=120.0)
    assert s_mid.elapsed_seconds == pytest.approx(20.0)
    assert s_mid.unspent_food_drops == 1
    assert s_mid.opponent_posture == OpponentPosture.FAST_TECH
    assert s_mid.enemy_race == "undead"

    # Brief 5s off-game (< 10s) does NOT reset match
    tracker.update(GameState(in_game=False), now=125.0)
    tracker.update(GameState(in_game=False), now=130.0)
    s_resumed = tracker.update(GameState(in_game=True, gold=200, lumber=140, food_used=19, food_max=30), now=131.0)
    assert s_resumed.elapsed_seconds == pytest.approx(31.0)
    assert s_resumed.unspent_food_drops == 1
    assert s_resumed.opponent_posture == OpponentPosture.FAST_TECH

    # Long off-game (>= 10s) resets match clock and state cleanly
    tracker.update(GameState(in_game=False), now=140.0)
    s_reset = tracker.update(GameState(in_game=False), now=150.0)
    assert s_reset.in_game is False
    assert s_reset.elapsed_seconds == pytest.approx(0.0)
    assert s_reset.unspent_food_drops == 0
    assert s_reset.floating_gold_seconds == pytest.approx(0.0)
    assert s_reset.opponent_posture == OpponentPosture.UNKNOWN
    assert s_reset.enemy_race is None

    # Next match starts fresh from new match_start_ts
    s_new = tracker.update(GameState(in_game=True, gold=500, lumber=150, food_used=5, food_max=10), now=200.0)
    assert s_new.elapsed_seconds == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# ReflexEngine tests
# ---------------------------------------------------------------------------


def test_reflex_ne_fast_tech_exempts_supply_guard_at_40_food_while_other_postures_fire() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    # fast_tech at 38/40 inside [165, 340] -> NO supply_guard
    fast_tech_state = GameState(
        in_game=True,
        elapsed_seconds=240.0,
        player_race="night_elf",
        opponent_posture=OpponentPosture.FAST_TECH,
        activity=ActivityState.BASE_MACRO,
        food_used=38,
        food_max=40,
        upkeep=UpkeepLevel.NONE,
    )
    alerts_ft = engine.evaluate(fast_tech_state, now=240.0)
    assert "supply_guard" not in [a.rule_id for a in alerts_ft]

    # early_pressure and unknown at 38/40 -> DOES fire supply_guard
    for posture in (OpponentPosture.EARLY_PRESSURE, OpponentPosture.UNKNOWN):
        engine.reset()
        state = fast_tech_state.model_copy(update={"opponent_posture": posture})
        alerts = engine.evaluate(state, now=240.0)
        rule_ids = [a.rule_id for a in alerts]
        assert "supply_guard" in rule_ids
        sg = next(a for a in alerts if a.rule_id == "supply_guard")
        assert sg.priority == AlertPriority.MACRO
        assert "Moon Well" in sg.text_en
        assert "月亮井" in sg.text_zh


def test_reflex_ne_lumber_shortage_mentions_early_losses_and_wisps() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    state = GameState(
        in_game=True,
        elapsed_seconds=260.0,
        player_race="night_elf",
        activity=ActivityState.BASE_MACRO,
        lumber_rate_per_min=155.0,
        unspent_food_drops=2,
        food_used=32,
        food_max=40,
    )
    alerts = engine.evaluate(state, now=260.0)
    lumber_alert = next(a for a in alerts if a.rule_id == "lumber_shortage")
    assert lumber_alert.priority == AlertPriority.MACRO
    assert lumber_alert.cooldown_seconds == pytest.approx(30.0)
    assert "loss" in lumber_alert.text_en.lower()
    assert "wisp" in lumber_alert.text_en.lower()
    assert "小精灵" in lumber_alert.text_zh

    # Without unspent_food_drops -> different wording without blaming losses
    state_no_loss = state.model_copy(update={"unspent_food_drops": 0})
    alerts_no_loss = engine.evaluate(state_no_loss, now=265.0)
    lumber_no_loss = next(a for a in alerts_no_loss if a.rule_id == "lumber_shortage")
    assert lumber_no_loss.text_en != lumber_alert.text_en
    assert lumber_no_loss.text_zh != lumber_alert.text_zh


def test_reflex_ud_destroyer_supply_trap_fires_at_48_of_50_after_7_min() -> None:
    ud = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml")
    engine = ReflexEngine(ud)

    state = GameState(
        in_game=True,
        elapsed_seconds=450.0,
        player_race="undead",
        activity=ActivityState.BASE_MACRO,
        food_used=48,
        food_max=50,
        upkeep=UpkeepLevel.NONE,
    )
    alerts = engine.evaluate(state, now=450.0)
    rule_ids = [a.rule_id for a in alerts]
    assert "destroyer_supply_trap" in rule_ids
    assert "upkeep_guard" in rule_ids

    trap = next(a for a in alerts if a.rule_id == "destroyer_supply_trap")
    assert trap.cooldown_seconds == pytest.approx(30.0)
    assert "Ziggurat" in trap.text_en
    assert "通灵塔" in trap.text_zh

    # Does NOT fire for Night Elf
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    ne_engine = ReflexEngine(ne)
    ne_alerts = ne_engine.evaluate(state.model_copy(update={"player_race": "night_elf"}), now=450.0)
    assert "destroyer_supply_trap" not in [a.rule_id for a in ne_alerts]


def test_reflex_in_battle_silences_macro_and_checkpoints_but_fires_critical() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    battle_state = GameState(
        in_game=True,
        elapsed_seconds=125.0,  # inside ne_early_shop checkpoint window
        player_race="night_elf",
        opponent_posture=OpponentPosture.EARLY_PRESSURE,
        activity=ActivityState.IN_BATTLE,
        food_used=28,
        food_max=30,  # would trigger supply_guard
        floating_gold_seconds=15.0,  # would trigger floating_gold
        idle_worker=True,  # would trigger idle_worker
        heroes=[HeroState(slot=1, hp_pct=0.18, mana_pct=0.5, alive=True)],
        minimap_events=[MinimapEvent(kind="attack_ping", quadrant="own_main")],
    )
    alerts = engine.evaluate(battle_state, now=125.0)
    rule_ids = [a.rule_id for a in alerts]

    assert set(rule_ids) == {"base_under_attack", "hero_low_hp"}
    assert all(a.priority == AlertPriority.CRITICAL for a in alerts)
    # Checkpoint was NOT consumed while suppressed by battle
    assert "ne_early_shop" not in engine.fired_checkpoints

    # Once battle ends, macro & checkpoint fire and alerts remain sorted by priority descending
    calm_state = battle_state.model_copy(update={"activity": ActivityState.BASE_MACRO})
    calm_alerts = engine.evaluate(calm_state, now=126.0)
    calm_ids = [a.rule_id for a in calm_alerts]
    assert "base_under_attack" in calm_ids
    assert "hero_low_hp" in calm_ids
    assert "supply_guard" in calm_ids
    assert "floating_gold" in calm_ids
    assert "idle_worker" in calm_ids
    assert "checkpoint:ne_early_shop" in calm_ids

    priorities = [a.priority for a in calm_alerts]
    assert priorities == sorted(priorities, reverse=True)

    # Checkpoint only fires once per match
    calm_alerts_2 = engine.evaluate(calm_state, now=127.0)
    assert "checkpoint:ne_early_shop" not in [a.rule_id for a in calm_alerts_2]


def test_reflex_mute_rule_suppresses_for_90s_and_reenables_after_expiry() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    state = GameState(
        in_game=True,
        elapsed_seconds=200.0,
        player_race="night_elf",
        opponent_posture=OpponentPosture.EARLY_PRESSURE,
        activity=ActivityState.BASE_MACRO,
        food_used=38,
        food_max=40,
    )

    assert "supply_guard" in [a.rule_id for a in engine.evaluate(state, now=200.0)]

    # Mute for 90s (Quick-Response d x 2)
    engine.mute_rule("supply_guard", until_ts=290.0)
    assert "supply_guard" not in [a.rule_id for a in engine.evaluate(state, now=201.0)]
    assert "supply_guard" not in [a.rule_id for a in engine.evaluate(state, now=289.9)]

    # Re-enabled once now >= until_ts
    assert "supply_guard" in [a.rule_id for a in engine.evaluate(state, now=290.0)]


def test_reflex_creep_risk_fires_when_creeping_with_low_hero_hp_and_nearby_enemy_blip() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    risky_state = GameState(
        in_game=True,
        elapsed_seconds=210.0,
        activity=ActivityState.MF_CREEPING,
        heroes=[HeroState(slot=1, hp_pct=0.45, mana_pct=0.4, alive=True)],
        minimap_events=[MinimapEvent(kind="enemy_blip", quadrant="center")],
    )
    alerts = engine.evaluate(risky_state, now=210.0)
    assert "creep_risk" in [a.rule_id for a in alerts]
    cr = next(a for a in alerts if a.rule_id == "creep_risk")
    assert cr.cooldown_seconds == pytest.approx(12.0)

    # Enemy far away in enemy_half -> no creep_risk
    far_state = risky_state.model_copy(
        update={"minimap_events": [MinimapEvent(kind="enemy_blip", quadrant="enemy_half")]}
    )
    assert "creep_risk" not in [a.rule_id for a in engine.evaluate(far_state, now=211.0)]

    # Healthy hero (>= 0.55) -> no creep_risk
    healthy_state = risky_state.model_copy(
        update={"heroes": [HeroState(slot=1, hp_pct=0.70, mana_pct=0.4, alive=True)]}
    )
    assert "creep_risk" not in [a.rule_id for a in engine.evaluate(healthy_state, now=212.0)]


def test_reflex_not_in_game_returns_empty() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)
    assert engine.evaluate(GameState(in_game=False, idle_worker=True), now=10.0) == []


def test_reflex_edge_cases_dead_hero_enemy_main_blip_and_supply_window_bounds() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    # Dead hero with hp_pct=0.0 must NOT trigger hero_low_hp or creep_risk;
    # enemy_blip in own_main triggers base_under_attack while natural does not.
    dead_hero_state = GameState(
        in_game=True,
        elapsed_seconds=220.0,
        activity=ActivityState.MF_CREEPING,
        heroes=[HeroState(slot=1, hp_pct=0.0, mana_pct=0.0, alive=False)],
        minimap_events=[MinimapEvent(kind="enemy_blip", quadrant="natural")],
        food_used=0,
        food_max=0,
    )
    alerts = engine.evaluate(dead_hero_state, now=220.0)
    rule_ids = [a.rule_id for a in alerts]
    assert "hero_low_hp" not in rule_ids
    assert "creep_risk" not in rule_ids
    assert "base_under_attack" not in rule_ids
    assert "supply_guard" not in rule_ids

    main_blip_state = dead_hero_state.model_copy(
        update={"minimap_events": [MinimapEvent(kind="enemy_blip", quadrant="own_main")]}
    )
    assert "base_under_attack" in [a.rule_id for a in engine.evaluate(main_blip_state, now=221.0)]

    # NE fast_tech supply hold only applies at food_max=40 inside [165, 340]
    after_window = GameState(
        in_game=True,
        elapsed_seconds=350.0,
        opponent_posture=OpponentPosture.FAST_TECH,
        food_used=38,
        food_max=40,
    )
    assert "supply_guard" in [a.rule_id for a in engine.evaluate(after_window, now=350.0)]

    two_wells_fast_tech = GameState(
        in_game=True,
        elapsed_seconds=200.0,
        opponent_posture=OpponentPosture.FAST_TECH,
        food_used=28,
        food_max=30,
    )
    assert "supply_guard" in [a.rule_id for a in engine.evaluate(two_wells_fast_tech, now=200.0)]


def test_tracker_and_reflex_end_to_end_pipeline() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    tracker = MatchTracker(player_race="night_elf")
    engine = ReflexEngine(ne)

    # Match starts at t=0, reaches t=210s with 3 Wisps (~120 lumber/min) after losing 1 Wisp
    tracker.update(GameState(in_game=True, gold=200, lumber=100, food_used=25, food_max=30), now=0.0)
    tracker.update(GameState(in_game=True, gold=200, lumber=100, food_used=24, food_max=30), now=190.0)
    tracker.update(GameState(in_game=True, gold=200, lumber=115, food_used=24, food_max=30), now=197.5)
    tracker.update(GameState(in_game=True, gold=200, lumber=130, food_used=24, food_max=30), now=205.0)
    state = tracker.update(GameState(in_game=True, gold=200, lumber=145, food_used=24, food_max=30), now=212.5)

    assert state.unspent_food_drops == 1
    assert state.lumber_rate_per_min == pytest.approx(120.0, abs=1.0)
    alerts = engine.evaluate(state, now=212.5)
    lumber_alert = next(a for a in alerts if a.rule_id == "lumber_shortage")
    assert "loss" in lumber_alert.text_en.lower()


def test_tracker_non_monotonic_and_non_finite_timestamps_and_invalid_init() -> None:
    with pytest.raises(ValueError):
        MatchTracker(player_race="naga")
    with pytest.raises(ValueError):
        MatchTracker(lumber_window_seconds=10.0)
    with pytest.raises(ValueError):
        MatchTracker(off_game_reset_seconds=-1.0)

    tracker = MatchTracker(player_race="Night_Elf")
    assert tracker.player_race == "night_elf"

    with pytest.raises(ValueError):
        tracker.update(GameState(in_game=True), now=float("nan"))
    with pytest.raises(ValueError):
        tracker.update(GameState(in_game=True), now=float("inf"))

    # Active match timestamps must not regress on out-of-order/backwards `now`
    tracker.update(GameState(in_game=True, gold=600, lumber=100, food_used=20, food_max=30), now=100.0)
    s_fwd = tracker.update(GameState(in_game=True, gold=600, lumber=120, food_used=20, food_max=30), now=110.0)
    assert s_fwd.elapsed_seconds == pytest.approx(10.0)
    assert s_fwd.floating_gold_seconds == pytest.approx(10.0)

    s_back = tracker.update(GameState(in_game=True, gold=600, lumber=120, food_used=20, food_max=30), now=95.0)
    assert s_back.elapsed_seconds == pytest.approx(10.0)
    assert s_back.floating_gold_seconds == pytest.approx(10.0)

    # Backwards timestamp during brief off-game must not corrupt off-game reset timer
    tracker.update(GameState(in_game=False), now=115.0)
    s_off_back = tracker.update(GameState(in_game=False), now=105.0)
    assert s_off_back.elapsed_seconds == pytest.approx(10.0)


def test_tracker_lumber_rate_across_brief_pause_and_long_gap_avoids_zero_dilution() -> None:
    tracker = MatchTracker(player_race="night_elf", lumber_window_seconds=40.0)

    # 4 Wisps = 160 lumber/min (+20 every 7.5s)
    tracker.update(GameState(in_game=True, lumber=100), now=0.0)
    tracker.update(GameState(in_game=True, lumber=120), now=7.5)
    s_before_pause = tracker.update(GameState(in_game=True, lumber=140), now=15.0)
    assert s_before_pause.lumber_rate_per_min == pytest.approx(160.0, abs=1.0)

    # Brief 5s Alt-Tab pause (< 10s reset): must re-baseline without diluting rate with 0-gain gap
    tracker.update(GameState(in_game=False), now=17.0)
    tracker.update(GameState(in_game=True, lumber=140), now=22.0)
    s_after_pause = tracker.update(GameState(in_game=True, lumber=160), now=29.5)
    assert s_after_pause.lumber_rate_per_min == pytest.approx(160.0, abs=1.0)

    # Long gap (> 40s window): old intervals evicted, re-baselined -> None until >= 15s fresh data
    s_long_gap = tracker.update(GameState(in_game=True, lumber=200), now=120.0)
    assert s_long_gap.lumber_rate_per_min is None
    tracker.update(GameState(in_game=True, lumber=220), now=127.5)
    s_recovered = tracker.update(GameState(in_game=True, lumber=240), now=135.0)
    assert s_recovered.lumber_rate_per_min == pytest.approx(160.0, abs=1.0)


def test_tracker_banking_food_dropout_and_unspent_food_drops_blackout_guard() -> None:
    tracker = MatchTracker(player_race="night_elf")

    # Banking at 49/50 No Upkeep
    tracker.update(
        GameState(in_game=True, gold=650, lumber=200, food_used=49, food_max=50, upkeep=UpkeepLevel.NONE),
        now=300.0,
    )
    # 1-frame OCR dropout where food_used=None must NOT falsely accumulate floating_gold_seconds
    s_dropout = tracker.update(
        GameState(in_game=True, gold=700, lumber=200, food_used=None, food_max=50, upkeep=UpkeepLevel.NONE),
        now=315.0,
    )
    assert s_dropout.floating_gold_seconds == pytest.approx(0.0)

    # Unspent food drop during total resource OCR blackout (both gold=None and lumber=None) must NOT increment
    s_blackout = tracker.update(
        GameState(in_game=True, gold=None, lumber=None, food_used=48, food_max=50, upkeep=UpkeepLevel.NONE),
        now=316.0,
    )
    assert s_blackout.unspent_food_drops == 0


def test_tracker_mf_creeping_in_own_main_marks_enemy_half_camp_cleared_by_enemy() -> None:
    map_profile = load_map_profile(REPO_ROOT / "maps" / "echo_isles.yaml")
    tracker = MatchTracker(player_race="night_elf", map_profile=map_profile)

    tracker.update(
        GameState(in_game=True, activity=ActivityState.MF_CREEPING),
        now=10.0,
        minimap_analysis=MinimapAnalysis(
            camera_quadrant="own_main",
            camp_dot_visible={
                "own_main_green_gnolls": True,
                "enemy_main_green_gnolls": True,
            },
        ),
    )

    # While we are MF_CREEPING in own_main, enemy_main camp disappears -> CLEARED_BY_ENEMY!
    s2 = tracker.update(
        GameState(in_game=True, activity=ActivityState.MF_CREEPING),
        now=50.0,
        minimap_analysis=MinimapAnalysis(
            camera_quadrant="own_main",
            camp_dot_visible={
                "own_main_green_gnolls": True,
                "enemy_main_green_gnolls": False,
            },
        ),
    )
    assert s2.camps["own_main_green_gnolls"].status == CampStatus.ALIVE
    assert s2.camps["enemy_main_green_gnolls"].status == CampStatus.CLEARED_BY_ENEMY


def test_reflex_muted_checkpoint_defers_reset_clears_mutes_and_readonly_views() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    engine = ReflexEngine(ne)

    state = GameState(
        in_game=True,
        elapsed_seconds=125.0,
        player_race="night_elf",
        opponent_posture=OpponentPosture.EARLY_PRESSURE,
        activity=ActivityState.BASE_MACRO,
    )

    # Mute checkpoint:ne_early_shop until t=130 -> deferred (NOT consumed)
    engine.mute_rule("checkpoint:ne_early_shop", until_ts=130.0)
    alerts_muted = engine.evaluate(state, now=125.0)
    assert "checkpoint:ne_early_shop" not in [a.rule_id for a in alerts_muted]
    assert "ne_early_shop" not in engine.fired_checkpoints

    # Read-only properties cannot be mutated externally
    assert isinstance(engine.fired_checkpoints, frozenset)
    with pytest.raises(TypeError):
        engine.muted_rules_until["supply_guard"] = 999.0  # type: ignore[index]

    # Once mute expires while still inside window [120, 145], checkpoint fires
    alerts_after = engine.evaluate(state.model_copy(update={"elapsed_seconds": 131.0}), now=131.0)
    assert "checkpoint:ne_early_shop" in [a.rule_id for a in alerts_after]
    assert "ne_early_shop" in engine.fired_checkpoints

    # reset() clears both fired_checkpoints and muted_rules_until
    engine.mute_rule("supply_guard", until_ts=500.0)
    engine.reset()
    assert len(engine.fired_checkpoints) == 0
    assert len(engine.muted_rules_until) == 0


def test_reflex_race_mismatch_non_finite_enemy_ping_and_ud_acolyte_idle() -> None:
    ud = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml")
    engine = ReflexEngine(ud)

    # Race mismatch raises ValueError
    with pytest.raises(ValueError):
        engine.evaluate(GameState(in_game=True, player_race="night_elf"), now=10.0)

    # Non-finite timestamps rejected
    with pytest.raises(ValueError):
        engine.evaluate(GameState(in_game=True, player_race="undead"), now=float("nan"))
    with pytest.raises(ValueError):
        engine.mute_rule("supply_guard", until_ts=float("inf"))

    # attack_ping in enemy_half does NOT trigger base_under_attack; natural DOES
    enemy_ping_state = GameState(
        in_game=True,
        elapsed_seconds=100.0,
        player_race="undead",
        idle_worker=True,
        minimap_events=[MinimapEvent(kind="attack_ping", quadrant="enemy_half")],
    )
    alerts = engine.evaluate(enemy_ping_state, now=100.0)
    rule_ids = [a.rule_id for a in alerts]
    assert "base_under_attack" not in rule_ids
    assert "idle_worker" in rule_ids

    # Undead F1 idle worker refers to Acolyte (侍僧), not Ghoul
    idle = next(a for a in alerts if a.rule_id == "idle_worker")
    assert "Acolyte" in idle.text_en
    assert "侍僧" in idle.text_zh

    natural_ping_state = enemy_ping_state.model_copy(
        update={"minimap_events": [MinimapEvent(kind="attack_ping", quadrant="natural")]}
    )
    assert "base_under_attack" in [a.rule_id for a in engine.evaluate(natural_ping_state, now=101.0)]


def test_playbook_validation_duplicates_bad_hold_window_and_not_in_game() -> None:
    ne = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    assert ne.due_checkpoints(GameState(in_game=False, elapsed_seconds=125.0), set()) == []

    # Duplicate checkpoint IDs rejected
    with pytest.raises(ValidationError):
        RacePlaybook(
            race="night_elf",
            name="Dupes",
            supply_building_en="Moon Well",
            supply_building_zh="月亮井",
            lumber_worker_en="Wisp",
            lumber_worker_zh="小精灵",
            lumber_rate_per_worker=40.0,
            min_lumber_rate_pre_t3=175.0,
            strategist_summary="summary",
            checkpoints=[
                PlaybookCheckpoint(id="dup", trigger_seconds=10.0, text_en="a", text_zh="甲"),
                PlaybookCheckpoint(id="dup", trigger_seconds=50.0, text_en="b", text_zh="乙"),
            ],
        )

    # Inverted or non-finite hold_supply_window_s rejected
    with pytest.raises(ValidationError):
        RacePlaybook(
            race="night_elf",
            name="BadWindow",
            supply_building_en="Moon Well",
            supply_building_zh="月亮井",
            lumber_worker_en="Wisp",
            lumber_worker_zh="小精灵",
            lumber_rate_per_worker=40.0,
            min_lumber_rate_pre_t3=175.0,
            hold_supply_window_s=(340.0, 165.0),
            strategist_summary="summary",
        )


def test_night_elf_playbook_for_patch_127_vs_20_plus() -> None:
    ne = load_playbook(Path(__file__).resolve().parent.parent / "playbooks" / "night_elf.yaml")
    ne_20 = ne.for_patch("2.0+")
    ne_127 = ne.for_patch("1.27")

    assert ne_20.lumber_rate_per_worker == pytest.approx(40.0)
    assert ne_20.min_lumber_rate_pre_t3 == pytest.approx(175.0)
    assert ne_127.lumber_rate_per_worker == pytest.approx(37.5)
    assert ne_127.min_lumber_rate_pre_t3 == pytest.approx(165.0)
    assert "PATCH 1.27 OVERRIDES" in ne_127.strategist_summary
    assert "Reht" in ne_127.strategist_summary
    assert "425g/100w" in ne_127.strategist_summary
    assert "PATCH 1.27 OVERRIDES" not in ne_20.strategist_summary


