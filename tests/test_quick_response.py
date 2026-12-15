from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from war3_solo_coach.brain.reflex import ReflexEngine
from war3_solo_coach.config import AppConfig, QuickResponseConfig, load_config
from war3_solo_coach.state.models import (
    ActivityState,
    GameState,
    OpponentPosture,
    QuickResponseEvent,
    UpkeepLevel,
)
from war3_solo_coach.state.playbook import load_playbook
from war3_solo_coach.state.tracker import MatchTracker
from war3_solo_coach.voice import QuickResponseController, apply_quick_response

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Config Validation Tests
# ---------------------------------------------------------------------------


def test_quick_response_config_defaults_and_example_yaml_loads():
    cfg = QuickResponseConfig()
    assert cfg.enabled is True
    assert cfg.double_tap_min_ms == 40.0
    assert cfg.double_tap_max_ms == 260.0
    assert cfg.micro_spam_settle_ms == 120.0
    assert cfg.question_window_seconds == 8.0
    assert cfg.mute_duration_seconds == 90.0
    assert cfg.per_signal_cooldown_ms == 2000.0
    assert cfg.ignore_with_modifiers is True
    assert cfg.foreground_only is True
    assert cfg.chat_pause is True
    assert cfg.bindings == {
        "QR_5": "5",
        "QR_6": "6",
        "QR_7": "7",
        "QR_A": "a",
        "QR_S": "s",
        "QR_D": "d",
    }

    app_cfg = load_config(PROJECT_ROOT / "config.example.yaml")
    assert isinstance(app_cfg, AppConfig)
    assert app_cfg.quick_response == cfg


def test_quick_response_config_rejects_invalid_bounds_and_bindings():
    # min >= max
    with pytest.raises(ValidationError):
        QuickResponseConfig(double_tap_min_ms=260.0, double_tap_max_ms=260.0)
    with pytest.raises(ValidationError):
        QuickResponseConfig(double_tap_min_ms=300.0, double_tap_max_ms=260.0)

    # Duplicate bindings (case-insensitive)
    with pytest.raises(ValidationError):
        QuickResponseConfig(
            bindings={
                "QR_5": "5",
                "QR_6": "6",
                "QR_7": "7",
                "QR_A": "A",
                "QR_S": "a",
                "QR_D": "d",
            }
        )

    # Missing required signal ID
    with pytest.raises(ValidationError):
        QuickResponseConfig(
            bindings={  # type: ignore[arg-type]
                "QR_5": "5",
                "QR_6": "6",
                "QR_7": "7",
                "QR_A": "a",
                "QR_S": "s",
            }
        )

    # Empty key binding
    with pytest.raises(ValidationError):
        QuickResponseConfig(
            bindings={
                "QR_5": "5",
                "QR_6": "6",
                "QR_7": "7",
                "QR_A": "   ",
                "QR_S": "s",
                "QR_D": "d",
            }
        )

    # Normalizes uppercase keys to lowercase
    normalized = QuickResponseConfig(
        bindings={
            "QR_5": "5",
            "QR_6": "6",
            "QR_7": "7",
            "QR_A": " Q ",
            "QR_S": "W",
            "QR_D": "E",
        }
    )
    assert normalized.bindings["QR_A"] == "q"
    assert normalized.bindings["QR_S"] == "w"
    assert normalized.bindings["QR_D"] == "e"


# ---------------------------------------------------------------------------
# 2. IDLE Mode Signals (Immediate 5/6/7 & Settled a/s/d)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "expected_signal", "expected_action"),
    [
        ("5", "QR_5", "set_posture_fast_tech"),
        ("6", "QR_6", "set_posture_early_pressure"),
        ("7", "QR_7", "set_posture_fast_expand"),
    ],
)
def test_idle_mode_number_keys_fire_immediately(
    key: str,
    expected_signal: str,
    expected_action: str,
):
    ctrl = QuickResponseController()
    assert ctrl.mode == "idle"
    assert ctrl.in_chat is False
    assert ctrl.active_question_id is None
    assert ctrl.last_timeout_default is None

    assert ctrl.on_key_down(key, now_ms=1000.0, match_elapsed_s=168.0) == []
    events = ctrl.on_key_down(key, now_ms=1120.0, match_elapsed_s=168.12)

    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, QuickResponseEvent)
    assert ev.signal_id == expected_signal
    assert ev.key == key
    assert ev.mode == "idle"
    assert ev.semantic_action == expected_action
    assert ev.question_id is None
    assert ev.match_elapsed_s == pytest.approx(168.12)


@pytest.mark.parametrize(
    ("key", "expected_signal", "expected_action"),
    [
        ("A", "QR_A", "scout_snapshot"),
        ("s", "QR_S", "ask_strategy"),
        ("D", "QR_D", "dismiss_mute"),
    ],
)
def test_idle_mode_home_row_keys_require_settle_delay(
    key: str,
    expected_signal: str,
    expected_action: str,
):
    ctrl = QuickResponseController()

    assert ctrl.on_key_down(key, now_ms=2000.0, match_elapsed_s=95.0) == []
    # 2nd tap stages settle (confirm_at_ms = 2120 + 120 = 2240)
    assert ctrl.on_key_down(key, now_ms=2120.0, match_elapsed_s=95.12) == []

    # Not yet settled at 2239ms
    assert ctrl.poll(now_ms=2239.0, match_elapsed_s=95.24) == []

    # Confirms at 2240ms
    events = ctrl.poll(now_ms=2240.0, match_elapsed_s=95.24)
    assert len(events) == 1
    ev = events[0]
    assert ev.signal_id == expected_signal
    assert ev.key == key.lower()
    assert ev.mode == "idle"
    assert ev.semantic_action == expected_action
    assert ev.question_id is None
    assert ev.match_elapsed_s == pytest.approx(95.24)

    # Subsequent poll emits nothing
    assert ctrl.poll(now_ms=2300.0) == []


def test_different_key_during_settle_does_not_cancel_settling_signal():
    ctrl = QuickResponseController()
    assert ctrl.on_key_down("a", now_ms=1000.0, match_elapsed_s=50.0) == []
    assert ctrl.on_key_down("a", now_ms=1100.0, match_elapsed_s=50.1) == []
    # Normal gameplay key "1" pressed while QR_A is settling
    assert ctrl.on_key_down("1", now_ms=1150.0, match_elapsed_s=50.15) == []
    events = ctrl.poll(now_ms=1220.0, match_elapsed_s=50.22)
    assert len(events) == 1
    assert events[0].signal_id == "QR_A"


# ---------------------------------------------------------------------------
# 3. Timing Bounds, Intervening Keys & Triple-Tap Micro-Spam Rejection
# ---------------------------------------------------------------------------


def test_double_tap_timing_bounds_and_intervening_key_rejection():
    ctrl = QuickResponseController()

    # Bounce < 40ms ignored
    assert ctrl.on_key_down("5", now_ms=1000.0) == []
    assert ctrl.on_key_down("5", now_ms=1030.0) == []  # 30ms bounce ignored
    # Too slow > 260ms from first tap -> treated as fresh first tap
    assert ctrl.on_key_down("5", now_ms=1300.0) == []
    # Exact boundary 260ms after 1300ms -> fires!
    events = ctrl.on_key_down("5", now_ms=1560.0)
    assert len(events) == 1
    assert events[0].signal_id == "QR_5"

    # Intervening key breaks double-tap pair
    assert ctrl.on_key_down("6", now_ms=5000.0) == []
    assert ctrl.on_key_down("x", now_ms=5050.0) == []
    assert ctrl.on_key_down("6", now_ms=5120.0) == []  # Fresh first tap, not pair
    # Second tap after fresh first tap -> fires at exact min boundary 40ms
    events_min = ctrl.on_key_down("6", now_ms=5160.0)
    assert len(events_min) == 1
    assert events_min[0].signal_id == "QR_6"


@pytest.mark.parametrize("key", ["a", "s", "d"])
def test_triple_tap_micro_spam_cancels_settling_signal(key: str):
    ctrl = QuickResponseController()

    assert ctrl.on_key_down(key, now_ms=1000.0) == []
    assert ctrl.on_key_down(key, now_ms=1090.0) == []
    # 3rd tap arrives 80ms later (< 120ms settle) -> cancels micro spam
    assert ctrl.on_key_down(key, now_ms=1170.0) == []

    assert ctrl.poll(now_ms=1300.0) == []
    assert ctrl.poll(now_ms=2000.0) == []


# ---------------------------------------------------------------------------
# 4. Modifiers, Foreground Guard, Chat Pause & Cooldown
# ---------------------------------------------------------------------------


def test_modifier_guard_blocks_and_clears_pending_tap():
    ctrl = QuickResponseController()

    # Ctrl+5 ignored
    assert ctrl.on_key_down("5", now_ms=1000.0, modifiers={"Ctrl"}) == []
    assert ctrl.on_key_down("5", now_ms=1100.0, modifiers={"ctrl"}) == []

    # Bare 5 followed by Ctrl+5 clears pending tap so next bare 5 cannot pair
    assert ctrl.on_key_down("5", now_ms=2000.0) == []
    assert ctrl.on_key_down("5", now_ms=2080.0, modifiers={"CTRL"}) == []
    assert ctrl.on_key_down("5", now_ms=2150.0) == []

    # Shift+a and Alt+6 ignored
    assert ctrl.on_key_down("a", now_ms=3000.0, modifiers={"shift"}) == []
    assert ctrl.on_key_down("a", now_ms=3100.0, modifiers={"shift"}) == []
    assert ctrl.poll(now_ms=3300.0) == []

    assert ctrl.on_key_down("6", now_ms=4000.0, modifiers={"Alt"}) == []
    assert ctrl.on_key_down("6", now_ms=4100.0, modifiers={"alt"}) == []


def test_foreground_guard_and_chat_pause_enter_esc():
    ctrl = QuickResponseController()

    # Background window ignores keys and clears pending
    assert ctrl.on_key_down("5", now_ms=1000.0, foreground_active=True) == []
    assert ctrl.on_key_down("5", now_ms=1100.0, foreground_active=False) == []
    assert ctrl.on_key_down("5", now_ms=1180.0, foreground_active=True) == []  # Fresh first tap

    # Enter opens chat -> all keys ignored until Enter or Esc
    assert ctrl.on_key_down("Return", now_ms=2000.0) == []
    assert ctrl.in_chat is True
    assert ctrl.on_key_down("5", now_ms=2100.0) == []
    assert ctrl.on_key_down("5", now_ms=2200.0) == []
    assert ctrl.on_key_down("a", now_ms=2300.0) == []
    assert ctrl.on_key_down("a", now_ms=2400.0) == []
    assert ctrl.poll(now_ms=2600.0) == []

    # Enter closes chat
    assert ctrl.on_key_down("enter", now_ms=3000.0) == []
    assert ctrl.in_chat is False
    assert ctrl.on_key_down("5", now_ms=3100.0) == []
    events = ctrl.on_key_down("5", now_ms=3200.0)
    assert len(events) == 1
    assert events[0].signal_id == "QR_5"

    # Esc exits chat
    assert ctrl.on_key_down("enter", now_ms=6000.0) == []
    assert ctrl.in_chat is True
    assert ctrl.on_key_down("Escape", now_ms=6200.0) == []
    assert ctrl.in_chat is False


def test_per_signal_cooldown_suppresses_duplicates_independently():
    ctrl = QuickResponseController()

    # Fire QR_5 at 1100ms
    assert ctrl.on_key_down("5", now_ms=1000.0) == []
    assert len(ctrl.on_key_down("5", now_ms=1100.0)) == 1

    # Attempt QR_5 again at 2500ms (< 1100 + 2000) -> suppressed
    assert ctrl.on_key_down("5", now_ms=2400.0) == []
    assert ctrl.on_key_down("5", now_ms=2500.0) == []

    # Different signal QR_6 is NOT on cooldown
    assert ctrl.on_key_down("6", now_ms=2600.0) == []
    events_6 = ctrl.on_key_down("6", now_ms=2700.0)
    assert len(events_6) == 1
    assert events_6[0].signal_id == "QR_6"

    # QR_5 works again at >= 3100ms
    assert ctrl.on_key_down("5", now_ms=3000.0) == []
    events_5 = ctrl.on_key_down("5", now_ms=3100.0)
    assert len(events_5) == 1
    assert events_5[0].signal_id == "QR_5"


# ---------------------------------------------------------------------------
# 5. AWAITING_ANSWER Mode & 8.0s Silent Timeout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "expected_signal", "expected_action", "needs_settle", "closes_question"),
    [
        ("5", "QR_5", "answer_a_yes", False, True),
        ("6", "QR_6", "answer_b_no", False, True),
        ("7", "QR_7", "answer_c_default", False, True),
        ("a", "QR_A", "visual_answer_scout", True, True),
        ("s", "QR_S", "repeat_clarify", True, False),
        ("d", "QR_D", "cancel_question", True, True),
    ],
)
def test_awaiting_answer_mode_all_six_keys(
    key: str,
    expected_signal: str,
    expected_action: str,
    needs_settle: bool,
    closes_question: bool,
):
    ctrl = QuickResponseController()
    ctrl.open_question("q_posture_01", now_ms=10_000.0, default_assumption="standard")
    assert ctrl.mode == "awaiting_answer"
    assert ctrl.active_question_id == "q_posture_01"

    assert ctrl.on_key_down(key, now_ms=11_000.0, match_elapsed_s=150.0) == []
    events = ctrl.on_key_down(key, now_ms=11_100.0, match_elapsed_s=150.1)
    if needs_settle:
        assert events == []
        events = ctrl.poll(now_ms=11_220.0, match_elapsed_s=150.22)

    assert len(events) == 1
    ev = events[0]
    assert ev.signal_id == expected_signal
    assert ev.mode == "awaiting_answer"
    assert ev.semantic_action == expected_action
    assert ev.question_id == "q_posture_01"

    if closes_question:
        assert ctrl.mode == "idle"
        assert ctrl.active_question_id is None
    else:
        assert ctrl.mode == "awaiting_answer"
        assert ctrl.active_question_id == "q_posture_01"


def test_question_silent_timeout_after_8s_records_default_assumption():
    ctrl = QuickResponseController()
    ctrl.open_question("q_expo_02", now_ms=10_000.0, default_assumption="standard")

    # Still open at 17_999ms
    assert ctrl.poll(now_ms=17_999.0) == []
    assert ctrl.mode == "awaiting_answer"
    assert ctrl.last_timeout_default is None

    # Expires silently at 18_000ms
    assert ctrl.poll(now_ms=18_000.0) == []
    assert ctrl.mode == "idle"
    assert ctrl.active_question_id is None
    assert ctrl.last_timeout_default == "standard"


def test_settling_signal_before_question_expiry_resolves_against_question():
    ctrl = QuickResponseController()
    ctrl.open_question("q_late_a", now_ms=10_000.0, default_assumption="standard")

    # 2nd tap at 17_800ms -> confirm_at_ms = 17_920ms < 18_000ms
    assert ctrl.on_key_down("a", now_ms=17_700.0, match_elapsed_s=177.7) == []
    assert ctrl.on_key_down("a", now_ms=17_800.0, match_elapsed_s=177.8) == []

    # Even if poll arrives late at 18_100ms, QR_A confirmed at 17_920ms BEFORE expiry
    events = ctrl.poll(now_ms=18_100.0, match_elapsed_s=178.1)
    assert len(events) == 1
    assert events[0].mode == "awaiting_answer"
    assert events[0].semantic_action == "visual_answer_scout"
    assert events[0].question_id == "q_late_a"
    assert ctrl.mode == "idle"
    assert ctrl.last_timeout_default is None


def test_disabled_controller_and_reset():
    disabled = QuickResponseController(QuickResponseConfig(enabled=False))
    assert disabled.on_key_down("5", now_ms=1000.0) == []
    assert disabled.on_key_down("5", now_ms=1100.0) == []

    ctrl = QuickResponseController()
    ctrl.open_question("q_reset", now_ms=1000.0, default_assumption="standard")
    ctrl.on_key_down("enter", now_ms=1100.0)
    assert ctrl.in_chat is True
    ctrl.reset()
    assert ctrl.mode == "idle"
    assert ctrl.in_chat is False
    assert ctrl.active_question_id is None
    assert ctrl.last_timeout_default is None


# ---------------------------------------------------------------------------
# 6. apply_quick_response Wiring to MatchTracker & ReflexEngine
# ---------------------------------------------------------------------------


def test_apply_quick_response_updates_tracker_posture_and_mutes_reflex_rule():
    playbook = load_playbook(PROJECT_ROOT / "playbooks/night_elf.yaml")
    tracker = MatchTracker(player_race="night_elf")
    reflex = ReflexEngine(playbook=playbook)

    # 1. Posture updates
    for signal_id, key, action, expected_posture in (
        ("QR_5", "5", "set_posture_fast_tech", OpponentPosture.FAST_TECH),
        ("QR_6", "6", "set_posture_early_pressure", OpponentPosture.EARLY_PRESSURE),
        ("QR_7", "7", "set_posture_fast_expand", OpponentPosture.FAST_EXPAND),
    ):
        ev = QuickResponseEvent(
            signal_id=signal_id,  # type: ignore[arg-type]
            key=key,
            mode="idle",
            semantic_action=action,
            match_elapsed_s=180.0,
        )
        effect = apply_quick_response(ev, tracker, reflex, now_s=180.0)
        assert tracker.opponent_posture == expected_posture
        assert effect["semantic_action"] == action
        assert effect["posture"] == expected_posture
        assert effect["trigger_vlm"] is False
        assert effect["muted_rule"] is None

    # 2. VLM triggers (scout_snapshot, ask_strategy, visual_answer_scout)
    ev_scout = QuickResponseEvent(
        signal_id="QR_A",
        key="a",
        mode="idle",
        semantic_action="scout_snapshot",
        match_elapsed_s=190.0,
    )
    eff_scout = apply_quick_response(ev_scout, tracker, reflex, now_s=190.0)
    assert eff_scout["trigger_vlm"] is True
    assert eff_scout["muted_rule"] is None

    # 3. dismiss_mute mutes last_alert_rule_id for 90s
    ev_mute = QuickResponseEvent(
        signal_id="QR_D",
        key="d",
        mode="idle",
        semantic_action="dismiss_mute",
        match_elapsed_s=200.0,
    )
    eff_mute = apply_quick_response(
        ev_mute,
        tracker,
        reflex,
        last_alert_rule_id="idle_worker",
        now_s=200.0,
        mute_duration_s=90.0,
    )
    assert eff_mute["muted_rule"] == "idle_worker"
    assert eff_mute["trigger_vlm"] is False

    idle_state = GameState(
        in_game=True,
        elapsed_seconds=210.0,
        player_race="night_elf",
        activity=ActivityState.BASE_MACRO,
        idle_worker=True,
        upkeep=UpkeepLevel.NONE,
    )
    assert all(a.rule_id != "idle_worker" for a in reflex.evaluate(idle_state, now=250.0))
    assert any(a.rule_id == "idle_worker" for a in reflex.evaluate(idle_state, now=295.0))

    # 4. cancel_question does NOT mute
    ev_cancel = QuickResponseEvent(
        signal_id="QR_D",
        key="d",
        mode="awaiting_answer",
        semantic_action="cancel_question",
        question_id="q1",
        match_elapsed_s=220.0,
    )
    eff_cancel = apply_quick_response(
        ev_cancel,
        tracker,
        reflex,
        last_alert_rule_id="supply_guard",
        now_s=220.0,
    )
    assert eff_cancel["muted_rule"] is None
    assert "supply_guard" not in reflex.muted_rules_until

    # 5. dismiss_mute without a prior alert is a clean no-op
    eff_noop = apply_quick_response(
        ev_mute,
        tracker,
        reflex,
        last_alert_rule_id=None,
        now_s=230.0,
    )
    assert eff_noop["muted_rule"] is None

    # 6. Invalid numeric inputs raise ValueError
    with pytest.raises(ValueError):
        apply_quick_response(ev_mute, tracker, reflex, now_s=float("nan"))
    with pytest.raises(ValueError):
        apply_quick_response(ev_mute, tracker, reflex, mute_duration_s=-1.0)


def test_quick_response_edge_cases_validation_zero_settle_and_late_expiry():
    # Zero micro_spam_settle_ms fires a/s/d immediately
    immediate_ctrl = QuickResponseController(QuickResponseConfig(micro_spam_settle_ms=0.0))
    assert immediate_ctrl.on_key_down("a", now_ms=1000.0) == []
    evs = immediate_ctrl.on_key_down("a", now_ms=1100.0)
    assert len(evs) == 1
    assert evs[0].signal_id == "QR_A"
    assert evs[0].semantic_action == "scout_snapshot"

    # Settling signal whose confirm_at_ms >= question_expires_at_ms expires question first,
    # then confirms signal in idle mode.
    ctrl = QuickResponseController()
    ctrl.open_question("q_expire_first", now_ms=10_000.0, default_assumption="standard")
    assert ctrl.on_key_down("a", now_ms=17_800.0, match_elapsed_s=178.0) == []
    assert ctrl.on_key_down("a", now_ms=17_900.0, match_elapsed_s=179.0) == []  # confirm at 18_020 >= 18_000

    late_evs = ctrl.poll(now_ms=18_050.0, match_elapsed_s=180.05)
    assert len(late_evs) == 1
    assert late_evs[0].mode == "idle"
    assert late_evs[0].semantic_action == "scout_snapshot"
    assert late_evs[0].question_id is None
    assert ctrl.last_timeout_default == "standard"
    assert ctrl.mode == "idle"

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError):
        ctrl.open_question("   ", now_ms=1000.0)
    with pytest.raises(ValueError):
        ctrl.open_question("q_nan", now_ms=float("nan"))
    with pytest.raises(ValueError):
        ctrl.poll(now_ms=float("inf"))
    with pytest.raises(ValueError):
        ctrl.on_key_down("5", now_ms=float("nan"))
    with pytest.raises(ValueError):
        ctrl.on_key_down("5", now_ms=1000.0, match_elapsed_s=-5.0)


# ---------------------------------------------------------------------------
# 7. Hardening & Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tap_count", [5, 6])
def test_five_and_six_tap_micro_spam_bursts_never_false_fire_and_recover(tap_count: int):
    ctrl = QuickResponseController()

    t = 1000.0
    for _ in range(tap_count):
        assert ctrl.on_key_down("a", now_ms=t) == []
        t += 80.0

    # Even well after settle window, nothing fires from the spam burst
    assert ctrl.poll(now_ms=t + 300.0) == []

    # Clean double-tap after the suppression window expires fires normally
    clean_t = t + 400.0
    assert ctrl.on_key_down("a", now_ms=clean_t, match_elapsed_s=120.0) == []
    assert ctrl.on_key_down("a", now_ms=clean_t + 100.0, match_elapsed_s=120.1) == []
    events = ctrl.poll(now_ms=clean_t + 220.0, match_elapsed_s=120.22)
    assert len(events) == 1
    assert events[0].signal_id == "QR_A"
    assert events[0].semantic_action == "scout_snapshot"


def test_pynput_modifier_names_and_targeted_settling_cancellation():
    ctrl = QuickResponseController()

    for mod in ("ctrl_l", "ctrl_r", "shift_l", "shift_r", "alt_l", "alt_r", "alt_gr", "Key.ctrl_l"):
        assert ctrl.on_key_down("5", now_ms=1000.0, modifiers={mod}) == []
        assert ctrl.on_key_down("5", now_ms=1100.0, modifiers={mod}) == []

    # Ctrl+1 during settling QR_A does NOT cancel unrelated QR_A
    assert ctrl.on_key_down("a", now_ms=5000.0, match_elapsed_s=60.0) == []
    assert ctrl.on_key_down("a", now_ms=5100.0, match_elapsed_s=60.1) == []
    assert ctrl.on_key_down("1", now_ms=5150.0, modifiers={"Key.ctrl_l"}) == []
    events = ctrl.poll(now_ms=5220.0, match_elapsed_s=60.22)
    assert len(events) == 1
    assert events[0].signal_id == "QR_A"

    # Ctrl+s during settling QR_S DOES cancel settling QR_S
    assert ctrl.on_key_down("s", now_ms=9000.0) == []
    assert ctrl.on_key_down("s", now_ms=9100.0) == []
    assert ctrl.on_key_down("s", now_ms=9150.0, modifiers={"ctrl_l"}) == []
    assert ctrl.poll(now_ms=9300.0) == []


def test_monotonic_now_ms_prevents_cooldown_lockout():
    ctrl = QuickResponseController()

    # Fire QR_5 at 5100ms
    assert ctrl.on_key_down("5", now_ms=5000.0) == []
    assert len(ctrl.on_key_down("5", now_ms=5100.0)) == 1

    # Backward clock jump (e.g. 1000ms) is clamped to 5100ms and does not corrupt state
    assert ctrl.poll(now_ms=1000.0) == []
    assert ctrl.on_key_down("5", now_ms=2000.0) == []
    assert ctrl.on_key_down("5", now_ms=2100.0) == []  # Clamped to 5100 -> dt=0 < min_ms

    # Once real clock reaches 7100ms (5100 + 2000ms cooldown), QR_5 fires cleanly again
    assert ctrl.on_key_down("5", now_ms=7050.0) == []
    events = ctrl.on_key_down("5", now_ms=7150.0)
    assert len(events) == 1
    assert events[0].signal_id == "QR_5"


def test_open_question_isolates_idle_settling_pending_tap_supersede_and_concurrent_settle():
    ctrl = QuickResponseController()

    # 1. QR_D settling in IDLE when open_question is called resolves as dismiss_mute
    #    without cancelling the newly opened question!
    assert ctrl.on_key_down("d", now_ms=1000.0, match_elapsed_s=40.0) == []
    assert ctrl.on_key_down("d", now_ms=1100.0, match_elapsed_s=40.1) == []  # confirm at 1220
    ctrl.open_question("q_new", now_ms=1150.0, default_assumption="standard")

    evs = ctrl.poll(now_ms=1220.0, match_elapsed_s=40.22)
    assert len(evs) == 1
    assert evs[0].signal_id == "QR_D"
    assert evs[0].mode == "idle"
    assert evs[0].semantic_action == "dismiss_mute"
    assert evs[0].question_id is None
    assert ctrl.mode == "awaiting_answer"
    assert ctrl.active_question_id == "q_new"

    # 2. open_question clears _pending_tap so a pre-question single tap cannot pair after open
    ctrl.reset()
    assert ctrl.on_key_down("5", now_ms=2000.0) == []
    ctrl.open_question("q_fresh", now_ms=2050.0)
    assert ctrl.on_key_down("5", now_ms=2120.0) == []  # Fresh 1st tap, not an accidental answer!
    assert ctrl.mode == "awaiting_answer"

    # 3. Superseding q1 with q2 drops stale settling signal from q1
    ctrl.reset()
    ctrl.open_question("q1", now_ms=3000.0)
    assert ctrl.on_key_down("d", now_ms=3100.0) == []
    assert ctrl.on_key_down("d", now_ms=3200.0) == []  # confirm at 3320 for q1
    ctrl.open_question("q2", now_ms=3250.0)
    assert ctrl.poll(now_ms=3350.0) == []
    assert ctrl.mode == "awaiting_answer"
    assert ctrl.active_question_id == "q2"

    # 4. Concurrent settling of QR_A and QR_S within 120ms both fire in chronological order
    ctrl.reset()
    assert ctrl.on_key_down("a", now_ms=4000.0, match_elapsed_s=80.0) == []
    assert ctrl.on_key_down("a", now_ms=4080.0, match_elapsed_s=80.08) == []  # confirm at 4200
    assert ctrl.on_key_down("s", now_ms=4100.0, match_elapsed_s=80.10) == []
    assert ctrl.on_key_down("s", now_ms=4160.0, match_elapsed_s=80.16) == []  # confirm at 4280
    both = ctrl.poll(now_ms=4300.0, match_elapsed_s=80.30)
    assert [e.signal_id for e in both] == ["QR_A", "QR_S"]
    assert [e.semantic_action for e in both] == ["scout_snapshot", "ask_strategy"]


def test_load_config_utf8_bom_and_whitespace_mute_rule_noop(tmp_path: Path):
    bom_cfg = tmp_path / "bom_config.yaml"
    bom_cfg.write_bytes(b"\xef\xbb\xbf" + b"language: zh\nrace: night_elf\n")
    loaded = load_config(bom_cfg)
    assert loaded.language == "zh"
    assert loaded.race == "night_elf"

    playbook = load_playbook(PROJECT_ROOT / "playbooks/night_elf.yaml")
    tracker = MatchTracker(player_race="night_elf")
    reflex = ReflexEngine(playbook=playbook)
    ev_mute = QuickResponseEvent(
        signal_id="QR_D",
        key="d",
        mode="idle",
        semantic_action="dismiss_mute",
        match_elapsed_s=100.0,
    )
    eff = apply_quick_response(ev_mute, tracker, reflex, last_alert_rule_id="   ", now_s=100.0)
    assert eff["muted_rule"] is None
    assert len(reflex.muted_rules_until) == 0


