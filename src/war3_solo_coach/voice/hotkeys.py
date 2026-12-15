from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any

from war3_solo_coach.state.models import QuickResponseEvent
from war3_solo_coach.voice.quick_response import QuickResponseController, QuickResponseMode

logger = logging.getLogger(__name__)

_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "enter": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "esc": "esc",
}

_MODIFIER_KEYS: frozenset[str] = frozenset(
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
        "cmd",
        "cmd_l",
        "cmd_r",
    }
)


def _normalize_token(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.startswith("key."):
        cleaned = cleaned[4:]
    if not cleaned:
        return ""
    return _KEY_ALIASES.get(cleaned, cleaned)


def _is_printable_non_control(text: str) -> bool:
    return bool(text) and all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in text)


def normalize_pynput_key(key: Any) -> str:
    """Normalize a string, pynput.keyboard.KeyCode, or pynput.keyboard.Key to a lowercase token."""
    if key is None:
        return ""

    if isinstance(key, str):
        return _normalize_token(key)

    name = getattr(key, "name", None)
    if isinstance(name, str) and name.strip():
        return _normalize_token(name)

    raw_vk = getattr(key, "vk", None)
    vk: int | None = raw_vk if (isinstance(raw_vk, int) and not isinstance(raw_vk, bool)) else None

    # 1. Cross-platform ASCII alphanumeric virtual keys (identical on Win32 VK and X11 keysyms):
    #    handles Windows Ctrl+V (vk=86, char='\x16'), Ctrl+5 (vk=53, char=None), Shift+5 (vk=53, char='%').
    if vk is not None:
        if 0x30 <= vk <= 0x39:
            return chr(vk)
        if 0x41 <= vk <= 0x5A:
            return chr(vk).lower()

    # 2. Printable non-control characters (preserves Linux X11 KeyCode(char='a', vk=97) before Win32 numpad).
    char = getattr(key, "char", None)
    if isinstance(char, str) and _is_printable_non_control(char):
        token = _normalize_token(char)
        if token:
            return token

    # 3. Win32 VK fallback when char is None or a control character: Pause, numpad 0..9, and F1..F24.
    if vk is not None:
        if vk == 0x13:
            return "pause"
        if 0x60 <= vk <= 0x69:
            return f"numpad_{vk - 0x60}"
        if 0x70 <= vk <= 0x87:
            return f"f{vk - 0x70 + 1}"

    return ""


def _safe_invoke(name: str, callback: Callable[..., Any], *args: Any) -> None:
    try:
        callback(*args)
    except Exception as exc:
        logger.warning("Hotkey callback %s raised an error: %s", name, exc)


class HotkeyBridge:
    """Thread-safe bridge from OS global key events to QuickResponseController, PTT, and Scout."""

    normalize_pynput_key = staticmethod(normalize_pynput_key)

    def __init__(
        self,
        quick_response: QuickResponseController,
        *,
        ptt_hotkey: str = "v",
        scout_hotkey: str = "f8",
        reset_hotkey: str = "f9",
        pause_hotkey: str = "pause",
        foreground_checker: Callable[[], bool] | None = None,
        on_quick_response: Callable[[QuickResponseEvent], None] | None = None,
        on_ptt_start: Callable[[], None] | None = None,
        on_ptt_stop: Callable[[], None] | None = None,
        on_scout: Callable[[], None] | None = None,
        on_reset: Callable[[], None] | None = None,
        on_pause_toggle: Callable[[], None] | None = None,
        clock_ms: Callable[[], float] | None = None,
    ) -> None:
        self._quick_response = quick_response
        self._ptt_hotkey: str = normalize_pynput_key(ptt_hotkey)
        self._scout_hotkey: str = normalize_pynput_key(scout_hotkey)
        self._reset_hotkey: str = normalize_pynput_key(reset_hotkey)
        self._pause_hotkey: str = normalize_pynput_key(pause_hotkey)
        self._foreground_checker = foreground_checker
        self._on_quick_response = on_quick_response
        self._on_ptt_start = on_ptt_start
        self._on_ptt_stop = on_ptt_stop
        self._on_scout = on_scout
        self._on_reset = on_reset
        self._on_pause_toggle = on_pause_toggle
        self._clock_ms: Callable[[], float] = (
            clock_ms if clock_ms is not None else (lambda: time.monotonic() * 1000.0)
        )

        self._lock = threading.Lock()
        self._held_modifiers: set[str] = set()
        self._ptt_held: bool = False
        self._scout_held: bool = False
        self._reset_held: bool = False
        self._pause_held: bool = False
        self._match_elapsed_s: float = 0.0

    @property
    def held_modifiers(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._held_modifiers)

    @property
    def ptt_held(self) -> bool:
        with self._lock:
            return self._ptt_held

    @property
    def scout_held(self) -> bool:
        with self._lock:
            return self._scout_held

    @property
    def reset_held(self) -> bool:
        with self._lock:
            return self._reset_held

    @property
    def pause_held(self) -> bool:
        with self._lock:
            return self._pause_held

    @property
    def in_chat(self) -> bool:
        with self._lock:
            return self._quick_response.in_chat

    @property
    def mode(self) -> QuickResponseMode:
        with self._lock:
            return self._quick_response.mode

    @property
    def active_question_id(self) -> str | None:
        with self._lock:
            return self._quick_response.active_question_id

    def set_match_elapsed(self, elapsed_s: float) -> None:
        if isinstance(elapsed_s, bool):
            raise TypeError(f"elapsed_s must be a real number, got bool {elapsed_s!r}")
        if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
            raise ValueError(f"elapsed_s must be finite and non-negative, got {elapsed_s}")
        with self._lock:
            self._match_elapsed_s = float(elapsed_s)

    def _resolve_ts_ms(self, now_ms: float | None) -> float:
        if now_ms is not None:
            if isinstance(now_ms, bool):
                raise TypeError(f"now_ms must be a numeric timestamp, got bool {now_ms!r}")
            return float(now_ms)
        ts = self._clock_ms()
        if isinstance(ts, bool):
            raise TypeError(f"clock_ms must return a numeric timestamp, got bool {ts!r}")
        return float(ts)

    def open_question(
        self,
        question_id: str,
        now_ms: float | None = None,
        default_assumption: str = "standard",
    ) -> None:
        ts_ms = self._resolve_ts_ms(now_ms)
        with self._lock:
            self._quick_response.open_question(
                question_id,
                ts_ms,
                default_assumption=default_assumption,
            )

    def _is_foreground_active(self) -> bool:
        if self._foreground_checker is None:
            return True
        try:
            return bool(self._foreground_checker())
        except Exception as exc:
            logger.warning("foreground_checker raised an error: %s", exc)
            return False

    def _clear_on_focus_loss_locked(self) -> bool:
        self._held_modifiers.clear()
        self._scout_held = False
        self._reset_held = False
        self._pause_held = False
        was_ptt_held = self._ptt_held
        self._ptt_held = False
        return was_ptt_held

    def handle_press(
        self,
        key: Any,
        now_ms: float | None = None,
    ) -> list[QuickResponseEvent]:
        if isinstance(now_ms, bool):
            raise TypeError(f"now_ms must be a numeric timestamp, got bool {now_ms!r}")

        norm = normalize_pynput_key(key)
        fg = self._is_foreground_active()

        if not norm:
            fire_ptt_stop = False
            if not fg:
                with self._lock:
                    fire_ptt_stop = self._clear_on_focus_loss_locked()
            if fire_ptt_stop and self._on_ptt_stop is not None:
                _safe_invoke("on_ptt_stop", self._on_ptt_stop)
            return []

        if norm in _MODIFIER_KEYS:
            fire_ptt_stop = False
            with self._lock:
                if fg:
                    self._held_modifiers.add(norm)
                else:
                    fire_ptt_stop = self._clear_on_focus_loss_locked()
            if fire_ptt_stop and self._on_ptt_stop is not None:
                _safe_invoke("on_ptt_stop", self._on_ptt_stop)
            return []

        ts_ms = self._resolve_ts_ms(now_ms)

        fire_ptt_stop = False
        fire_ptt_start = False
        fire_scout = False
        fire_reset = False
        fire_pause_toggle = False
        with self._lock:
            if not fg:
                fire_ptt_stop = self._clear_on_focus_loss_locked()

            mods = frozenset(self._held_modifiers)
            elapsed = self._match_elapsed_s
            in_chat = self._quick_response.in_chat

            if self._ptt_hotkey and norm == self._ptt_hotkey and fg and not mods and not in_chat:
                if not self._ptt_held:
                    self._ptt_held = True
                    fire_ptt_start = True

            if self._scout_hotkey and norm == self._scout_hotkey and fg and not mods and not in_chat:
                if not self._scout_held:
                    self._scout_held = True
                    fire_scout = True

            if self._reset_hotkey and norm == self._reset_hotkey and fg and not mods and not in_chat:
                if not self._reset_held:
                    self._reset_held = True
                    fire_reset = True

            if self._pause_hotkey and norm == self._pause_hotkey and fg and not mods and not in_chat:
                if not self._pause_held:
                    self._pause_held = True
                    fire_pause_toggle = True

            events = self._quick_response.on_key_down(
                norm,
                ts_ms,
                modifiers=mods,
                foreground_active=fg,
                match_elapsed_s=elapsed,
            )

        if fire_ptt_stop and self._on_ptt_stop is not None:
            _safe_invoke("on_ptt_stop", self._on_ptt_stop)
        if fire_ptt_start and self._on_ptt_start is not None:
            _safe_invoke("on_ptt_start", self._on_ptt_start)
        if fire_scout and self._on_scout is not None:
            _safe_invoke("on_scout", self._on_scout)
        if fire_reset and self._on_reset is not None:
            _safe_invoke("on_reset", self._on_reset)
        if fire_pause_toggle and self._on_pause_toggle is not None:
            _safe_invoke("on_pause_toggle", self._on_pause_toggle)
        if self._on_quick_response is not None:
            for ev in events:
                _safe_invoke("on_quick_response", self._on_quick_response, ev)

        return events

    def handle_release(self, key: Any) -> None:
        norm = normalize_pynput_key(key)
        if not norm:
            return

        fire_ptt_stop = False
        with self._lock:
            if norm in _MODIFIER_KEYS:
                self._held_modifiers.discard(norm)
                return
            if self._scout_hotkey and norm == self._scout_hotkey:
                self._scout_held = False
            if self._reset_hotkey and norm == self._reset_hotkey:
                self._reset_held = False
            if self._pause_hotkey and norm == self._pause_hotkey:
                self._pause_held = False
            if self._ptt_hotkey and norm == self._ptt_hotkey and self._ptt_held:
                self._ptt_held = False
                fire_ptt_stop = True

        if fire_ptt_stop and self._on_ptt_stop is not None:
            _safe_invoke("on_ptt_stop", self._on_ptt_stop)

    def poll(self, now_ms: float | None = None) -> list[QuickResponseEvent]:
        ts_ms = self._resolve_ts_ms(now_ms)
        fg = self._is_foreground_active()

        fire_ptt_stop = False
        with self._lock:
            if not fg:
                fire_ptt_stop = self._clear_on_focus_loss_locked()
            events = self._quick_response.poll(ts_ms, match_elapsed_s=self._match_elapsed_s)

        if fire_ptt_stop and self._on_ptt_stop is not None:
            _safe_invoke("on_ptt_stop", self._on_ptt_stop)
        if self._on_quick_response is not None:
            for ev in events:
                _safe_invoke("on_quick_response", self._on_quick_response, ev)

        return events

    def reset(self) -> None:
        with self._lock:
            self._held_modifiers.clear()
            self._scout_held = False
            self._reset_held = False
            self._pause_held = False
            was_ptt_held = self._ptt_held
            self._ptt_held = False
            self._quick_response.reset()

        if was_ptt_held and self._on_ptt_stop is not None:
            _safe_invoke("on_ptt_stop", self._on_ptt_stop)


class GlobalHotkeyListener:
    """Lazy wrapper around pynput.keyboard.Listener forwarding events into HotkeyBridge."""

    def __init__(
        self,
        bridge: HotkeyBridge,
        *,
        listener_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._bridge = bridge
        self._listener_factory = listener_factory
        self._listener: Any | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _is_listener_alive(listener: Any) -> bool:
        is_alive_fn = getattr(listener, "is_alive", None)
        if callable(is_alive_fn):
            try:
                if not bool(is_alive_fn()):
                    return False
            except Exception:
                return False
        if not bool(getattr(listener, "running", True)):
            return False
        return True

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._listener is None:
                return False
            if not self._is_listener_alive(self._listener):
                self._listener = None
                return False
            return True

    def start(self) -> bool:
        with self._lock:
            if self._listener is not None:
                if self._is_listener_alive(self._listener):
                    return True
                self._listener = None
            try:
                def _on_press(key: Any, *_args: Any) -> None:
                    try:
                        self._bridge.handle_press(key)
                    except Exception as exc:
                        logger.warning("Global hotkey on_press handler failed: %s", exc)

                def _on_release(key: Any, *_args: Any) -> None:
                    try:
                        self._bridge.handle_release(key)
                    except Exception as exc:
                        logger.warning("Global hotkey on_release handler failed: %s", exc)

                if self._listener_factory is not None:
                    listener = self._listener_factory(
                        on_press=_on_press,
                        on_release=_on_release,
                    )
                else:
                    from pynput import keyboard

                    listener = keyboard.Listener(
                        on_press=_on_press,
                        on_release=_on_release,
                    )

                if hasattr(listener, "daemon"):
                    try:
                        listener.daemon = True
                    except Exception:
                        pass
                listener.start()
                self._listener = listener
                return True
            except Exception as exc:
                logger.warning("Global hotkey listener unavailable: %s", exc)
                self._listener = None
                return False

    def stop(self) -> None:
        with self._lock:
            listener = self._listener
            self._listener = None

        if listener is None:
            return

        try:
            listener.stop()
        except Exception as exc:
            logger.debug("Ignoring error while stopping global hotkey listener: %s", exc)

        join_fn = getattr(listener, "join", None)
        if callable(join_fn) and listener is not threading.current_thread():
            try:
                join_fn(timeout=1.0)
            except TypeError:
                try:
                    join_fn()
                except Exception as exc:
                    logger.debug("Ignoring error while joining global hotkey listener: %s", exc)
            except Exception as exc:
                logger.debug("Ignoring error while joining global hotkey listener: %s", exc)

    def __enter__(self) -> GlobalHotkeyListener:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
