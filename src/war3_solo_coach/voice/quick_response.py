from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from war3_solo_coach.brain.reflex import ReflexEngine
from war3_solo_coach.config import QuickResponseConfig, QuickResponseSignalId
from war3_solo_coach.state.models import OpponentPosture, QuickResponseEvent
from war3_solo_coach.state.tracker import MatchTracker

QuickResponseMode = Literal["idle", "awaiting_answer"]

_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "enter": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "esc": "esc",
}

_IGNORED_MODIFIERS: frozenset[str] = frozenset(
    {
        "ctrl",
        "control",
        "lctrl",
        "rctrl",
        "ctrl_l",
        "ctrl_r",
        "control_l",
        "control_r",
        "shift",
        "lshift",
        "rshift",
        "shift_l",
        "shift_r",
        "alt",
        "lalt",
        "ralt",
        "alt_l",
        "alt_r",
        "alt_gr",
    }
)

_SETTLING_SIGNALS: frozenset[QuickResponseSignalId] = frozenset({"QR_A", "QR_S", "QR_D"})

_IDLE_ACTIONS: dict[QuickResponseSignalId, str] = {
    "QR_5": "set_posture_fast_tech",
    "QR_6": "set_posture_early_pressure",
    "QR_7": "set_posture_fast_expand",
    "QR_A": "scout_snapshot",
    "QR_S": "ask_strategy",
    "QR_D": "dismiss_mute",
}

_AWAITING_ACTIONS: dict[QuickResponseSignalId, tuple[str, bool]] = {
    # signal_id -> (semantic_action, closes_question)
    "QR_5": ("answer_a_yes", True),
    "QR_6": ("answer_b_no", True),
    "QR_7": ("answer_c_default", True),
    "QR_A": ("visual_answer_scout", True),
    "QR_S": ("repeat_clarify", False),
    "QR_D": ("cancel_question", True),
}

_POSTURE_BY_ACTION: dict[str, OpponentPosture] = {
    "set_posture_fast_tech": OpponentPosture.FAST_TECH,
    "set_posture_early_pressure": OpponentPosture.EARLY_PRESSURE,
    "set_posture_fast_expand": OpponentPosture.FAST_EXPAND,
}

_VLM_TRIGGER_ACTIONS: frozenset[str] = frozenset(
    {
        "scout_snapshot",
        "visual_answer_scout",
        "ask_strategy",
    }
)


def _normalize_key(key: str) -> str:
    cleaned = key.strip().lower()
    return _KEY_ALIASES.get(cleaned, cleaned)


def _normalize_modifier(mod: str) -> str:
    cleaned = mod.strip().lower()
    if cleaned.startswith("key."):
        cleaned = cleaned[4:]
    return cleaned


def _has_ignored_modifier(modifiers: set[str] | frozenset[str]) -> bool:
    return any(_normalize_modifier(mod) in _IGNORED_MODIFIERS for mod in modifiers)


def _validate_finite_ms(now_ms: float) -> float:
    if not math.isfinite(now_ms):
        raise ValueError(f"now_ms must be finite, got {now_ms}")
    return float(now_ms)


def _validate_match_elapsed(match_elapsed_s: float) -> float:
    if not math.isfinite(match_elapsed_s) or match_elapsed_s < 0.0:
        raise ValueError(
            f"match_elapsed_s must be finite and non-negative, got {match_elapsed_s}"
        )
    return float(match_elapsed_s)


@dataclass
class _SettlingSignal:
    signal_id: QuickResponseSignalId
    key: str
    triggered_at_ms: float
    confirm_at_ms: float
    match_elapsed_s: float
    origin_mode: QuickResponseMode
    origin_question_id: str | None


class QuickResponseController:
    """Deterministic, OS-independent state machine for a/s/d/5/6/7 double-tap signals."""

    def __init__(self, config: QuickResponseConfig | None = None) -> None:
        self.config: QuickResponseConfig = config or QuickResponseConfig()
        self._key_to_signal: dict[str, QuickResponseSignalId] = {
            _normalize_key(bound_key): signal_id
            for signal_id, bound_key in self.config.bindings.items()
        }

        self._mode: QuickResponseMode = "idle"
        self._in_chat: bool = False
        self._active_question_id: str | None = None
        self._question_expires_at_ms: float | None = None
        self._default_assumption: str | None = None
        self._last_timeout_default: str | None = None

        self._last_now_ms: float | None = None
        self._pending_tap: tuple[QuickResponseSignalId, float] | None = None
        self._settling: dict[QuickResponseSignalId, _SettlingSignal] = {}
        self._spam_suppressed_until: dict[QuickResponseSignalId, float] = {}
        self._last_fired_ms: dict[QuickResponseSignalId, float] = {}

    @property
    def mode(self) -> QuickResponseMode:
        return self._mode

    @property
    def in_chat(self) -> bool:
        return self._in_chat

    @property
    def active_question_id(self) -> str | None:
        return self._active_question_id

    @property
    def last_timeout_default(self) -> str | None:
        return self._last_timeout_default

    def reset(self) -> None:
        self._mode = "idle"
        self._in_chat = False
        self._active_question_id = None
        self._question_expires_at_ms = None
        self._default_assumption = None
        self._last_timeout_default = None
        self._last_now_ms = None
        self._pending_tap = None
        self._settling.clear()
        self._spam_suppressed_until.clear()
        self._last_fired_ms.clear()

    def _advance_clock(self, now_ms: float) -> float:
        now_f = _validate_finite_ms(now_ms)
        if self._last_now_ms is not None and now_f < self._last_now_ms:
            now_f = self._last_now_ms
        self._last_now_ms = now_f
        return now_f

    def open_question(
        self,
        question_id: str,
        now_ms: float,
        default_assumption: str = "standard",
    ) -> None:
        now_f = self._advance_clock(now_ms)
        cleaned_id = question_id.strip()
        if not cleaned_id:
            raise ValueError("question_id must be a non-empty string")

        self._pending_tap = None
        self._mode = "awaiting_answer"
        self._active_question_id = cleaned_id
        self._question_expires_at_ms = now_f + self.config.question_window_seconds * 1000.0
        self._default_assumption = default_assumption
        self._last_timeout_default = None

    def _expire_question_if_due(self, at_ms: float) -> None:
        if (
            self._mode == "awaiting_answer"
            and self._question_expires_at_ms is not None
            and at_ms >= self._question_expires_at_ms
        ):
            self._last_timeout_default = self._default_assumption
            self._mode = "idle"
            self._active_question_id = None
            self._question_expires_at_ms = None
            self._default_assumption = None

    def _is_on_cooldown(self, signal_id: QuickResponseSignalId, at_ms: float) -> bool:
        last_ms = self._last_fired_ms.get(signal_id)
        if last_ms is None:
            return False
        return (at_ms - last_ms) < self.config.per_signal_cooldown_ms

    def _emit_signal(
        self,
        signal_id: QuickResponseSignalId,
        key: str,
        at_ms: float,
        match_elapsed_s: float,
        *,
        force_idle: bool = False,
    ) -> QuickResponseEvent:
        self._last_fired_ms[signal_id] = at_ms

        if not force_idle and self._mode == "awaiting_answer":
            semantic_action, closes_question = _AWAITING_ACTIONS[signal_id]
            event = QuickResponseEvent(
                signal_id=signal_id,
                key=key,
                mode="awaiting_answer",
                semantic_action=semantic_action,
                question_id=self._active_question_id,
                match_elapsed_s=match_elapsed_s,
            )
            if closes_question:
                self._mode = "idle"
                self._active_question_id = None
                self._question_expires_at_ms = None
                self._default_assumption = None
            return event

        return QuickResponseEvent(
            signal_id=signal_id,
            key=key,
            mode="idle",
            semantic_action=_IDLE_ACTIONS[signal_id],
            question_id=None,
            match_elapsed_s=match_elapsed_s,
        )

    def poll(
        self,
        now_ms: float,
        match_elapsed_s: float = 0.0,
    ) -> list[QuickResponseEvent]:
        now_f = self._advance_clock(now_ms)
        elapsed_f = _validate_match_elapsed(match_elapsed_s)

        events: list[QuickResponseEvent] = []

        due = sorted(
            (sig for sig in self._settling.values() if sig.confirm_at_ms <= now_f),
            key=lambda sig: sig.confirm_at_ms,
        )
        for pending in due:
            self._settling.pop(pending.signal_id, None)
            self._expire_question_if_due(pending.confirm_at_ms)
            if self._is_on_cooldown(pending.signal_id, pending.confirm_at_ms):
                continue

            event_elapsed = elapsed_f if elapsed_f > 0.0 else pending.match_elapsed_s
            if pending.origin_mode == "idle":
                events.append(
                    self._emit_signal(
                        pending.signal_id,
                        pending.key,
                        pending.confirm_at_ms,
                        event_elapsed,
                        force_idle=True,
                    )
                )
            elif (
                self._mode == "awaiting_answer"
                and pending.origin_question_id != self._active_question_id
            ):
                # Drop stale settling signal from a superseded question.
                continue
            else:
                events.append(
                    self._emit_signal(
                        pending.signal_id,
                        pending.key,
                        pending.confirm_at_ms,
                        event_elapsed,
                    )
                )

        self._expire_question_if_due(now_f)
        return events

    def on_key_down(
        self,
        key: str,
        now_ms: float,
        *,
        modifiers: set[str] | frozenset[str] = frozenset(),
        foreground_active: bool = True,
        match_elapsed_s: float = 0.0,
    ) -> list[QuickResponseEvent]:
        elapsed_f = _validate_match_elapsed(match_elapsed_s)
        if not self.config.enabled:
            _validate_finite_ms(now_ms)
            return []

        now_f = self._advance_clock(now_ms)
        events = self.poll(now_f, elapsed_f)

        # 1. Foreground guard
        if self.config.foreground_only and not foreground_active:
            self._pending_tap = None
            self._settling.clear()
            return events

        norm_key = _normalize_key(key)

        # 2. Chat pause guard
        if self.config.chat_pause:
            if norm_key == "enter":
                self._in_chat = not self._in_chat
                self._pending_tap = None
                self._settling.clear()
                return events
            if norm_key == "esc":
                self._in_chat = False
                self._pending_tap = None
                self._settling.clear()
                return events
            if self._in_chat:
                return events

        signal_id = self._key_to_signal.get(norm_key)

        # 3. Modifier guard (Ctrl/Shift/Alt, including pynput sided names)
        if self.config.ignore_with_modifiers and _has_ignored_modifier(modifiers):
            self._pending_tap = None
            if signal_id is not None:
                self._settling.pop(signal_id, None)
            return events

        # 4. Triple-tap & 5+ rapid micro-spam rejection for the same key
        suppress_window_ms = max(self.config.double_tap_max_ms, self.config.micro_spam_settle_ms)
        if signal_id is not None:
            settling = self._settling.get(signal_id)
            if settling is not None and now_f < settling.confirm_at_ms:
                del self._settling[signal_id]
                self._pending_tap = None
                self._spam_suppressed_until[signal_id] = now_f + suppress_window_ms
                return events

            suppressed_until = self._spam_suppressed_until.get(signal_id)
            if suppressed_until is not None:
                if now_f < suppressed_until:
                    self._spam_suppressed_until[signal_id] = now_f + suppress_window_ms
                    self._pending_tap = None
                    return events
                del self._spam_suppressed_until[signal_id]

        # 5. Unbound keys break pending double-tap pair (but leave settling of other keys intact)
        if signal_id is None:
            self._pending_tap = None
            return events

        # 6. Double-tap timing evaluation
        if self._pending_tap is not None and self._pending_tap[0] == signal_id:
            dt = now_f - self._pending_tap[1]
            if dt < self.config.double_tap_min_ms:
                # Hardware bounce / key repeat faster than min threshold
                return events
            if dt <= self.config.double_tap_max_ms:
                self._pending_tap = None
                if self._is_on_cooldown(signal_id, now_f):
                    return events
                if signal_id in _SETTLING_SIGNALS and self.config.micro_spam_settle_ms > 0.0:
                    self._settling[signal_id] = _SettlingSignal(
                        signal_id=signal_id,
                        key=norm_key,
                        triggered_at_ms=now_f,
                        confirm_at_ms=now_f + self.config.micro_spam_settle_ms,
                        match_elapsed_s=elapsed_f,
                        origin_mode=self._mode,
                        origin_question_id=self._active_question_id,
                    )
                else:
                    events.append(self._emit_signal(signal_id, norm_key, now_f, elapsed_f))
                return events

        # Fresh first tap (either no pending tap, different bound key, or > double_tap_max_ms)
        self._pending_tap = (signal_id, now_f)
        return events


def apply_quick_response(
    event: QuickResponseEvent,
    tracker: MatchTracker,
    reflex: ReflexEngine,
    *,
    last_alert_rule_id: str | None = None,
    now_s: float = 0.0,
    mute_duration_s: float = 90.0,
) -> dict[str, object]:
    """Apply a confirmed QuickResponseEvent to live MatchTracker and ReflexEngine state."""
    if not math.isfinite(now_s):
        raise ValueError(f"now_s must be finite, got {now_s}")
    if not math.isfinite(mute_duration_s) or mute_duration_s < 0.0:
        raise ValueError(f"mute_duration_s must be finite and non-negative, got {mute_duration_s}")

    posture = _POSTURE_BY_ACTION.get(event.semantic_action)
    if posture is not None:
        tracker.set_opponent_posture(posture)

    muted_rule: str | None = None
    cleaned_rule_id = last_alert_rule_id.strip() if last_alert_rule_id is not None else ""
    if event.semantic_action == "dismiss_mute" and cleaned_rule_id:
        reflex.mute_rule(cleaned_rule_id, until_ts=float(now_s) + float(mute_duration_s))
        muted_rule = cleaned_rule_id

    return {
        "semantic_action": event.semantic_action,
        "posture": posture,
        "trigger_vlm": event.semantic_action in _VLM_TRIGGER_ACTIONS,
        "muted_rule": muted_rule,
    }
