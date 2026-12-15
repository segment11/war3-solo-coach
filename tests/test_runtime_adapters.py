from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from war3_solo_coach.capture import (
    FrameSource,
    WindowRect,
    WindowsScreenFrameSource,
    enable_windows_dpi_awareness,
    find_war3_window,
)
from war3_solo_coach.config import QuickResponseConfig
from war3_solo_coach.state.models import QuickResponseEvent
from war3_solo_coach.voice import (
    GlobalHotkeyListener,
    HotkeyBridge,
    QuickResponseController,
)
from war3_solo_coach.voice.hotkeys import normalize_pynput_key


# ---------------------------------------------------------------------------
# Test Helpers / Fakes
# ---------------------------------------------------------------------------


class _FakeMSS:
    def __init__(
        self,
        shot: Any = None,
        *,
        grab_error: Exception | None = None,
    ) -> None:
        self.shot = shot
        self.grab_error = grab_error
        self.grab_calls: list[dict[str, int]] = []
        self.close_calls: int = 0

    def grab(self, monitor: dict[str, int]) -> Any:
        self.grab_calls.append(dict(monitor))
        if self.grab_error is not None:
            raise self.grab_error
        return self.shot

    def close(self) -> None:
        self.close_calls += 1


@dataclass
class _FakeKeyCode:
    char: str | None = None
    vk: int | None = None


@dataclass
class _FakeKey:
    name: str


class _FakePynputListener:
    def __init__(self, on_press: Any, on_release: Any) -> None:
        self.on_press = on_press
        self.on_release = on_release
        self.daemon: bool = False
        self.started: bool = False
        self.stopped: bool = False
        self.joined: bool = False
        self.start_calls: int = 0
        self.stop_calls: int = 0
        self.alive: bool = True
        self.running: bool = True

    def is_alive(self) -> bool:
        return self.alive

    def start(self) -> None:
        self.started = True
        self.start_calls += 1

    def stop(self) -> None:
        self.stopped = True
        self.alive = False
        self.running = False
        self.stop_calls += 1

    def join(self, timeout: float | None = None) -> None:
        self.joined = True


# ---------------------------------------------------------------------------
# 1. WindowRect & Non-Windows Platform Helpers
# ---------------------------------------------------------------------------


def test_window_rect_validation_and_mss_monitor():
    rect = WindowRect(
        left=100,
        top=200,
        width=1920,
        height=1080,
        title="Warcraft III",
        is_foreground=True,
        is_elevated=False,
    )
    assert rect.to_mss_monitor() == {
        "left": 100,
        "top": 200,
        "width": 1920,
        "height": 1080,
    }

    with pytest.raises(ValidationError):
        WindowRect(left=0, top=0, width=0, height=1080)
    with pytest.raises(ValidationError):
        WindowRect(left=0, top=0, width=1920, height=-10)


def test_windows_helpers_safe_on_non_windows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("war3_solo_coach.capture.screen.sys.platform", "linux")
    assert enable_windows_dpi_awareness() is False
    assert find_war3_window(["Warcraft III", "War3"]) is None
    assert find_war3_window([]) is None


def test_enable_windows_dpi_awareness_fallback_chain(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    monkeypatch.setattr("war3_solo_coach.capture.screen.sys.platform", "win32")

    # 1. Per-Monitor V2 succeeds
    calls: list[str] = []
    windll_v2 = SimpleNamespace(
        user32=SimpleNamespace(
            SetProcessDpiAwarenessContext=lambda ctx: (calls.append("v2"), 1)[1],
            SetProcessDPIAware=lambda: (calls.append("system"), 1)[1],
        ),
        shcore=SimpleNamespace(
            SetProcessDpiAwareness=lambda mode: (calls.append(f"shcore:{mode}"), 0)[1],
        ),
    )
    monkeypatch.setattr("war3_solo_coach.capture.screen.ctypes.windll", windll_v2, raising=False)
    assert enable_windows_dpi_awareness() is True
    assert calls == ["v2"]

    # 2. V2 unavailable -> falls back to shcore SetProcessDpiAwareness(2)
    calls.clear()
    windll_shcore = SimpleNamespace(
        user32=SimpleNamespace(
            SetProcessDPIAware=lambda: (calls.append("system"), 1)[1],
        ),
        shcore=SimpleNamespace(
            SetProcessDpiAwareness=lambda mode: (calls.append(f"shcore:{mode}"), 0)[1],
        ),
    )
    monkeypatch.setattr("war3_solo_coach.capture.screen.ctypes.windll", windll_shcore, raising=False)
    assert enable_windows_dpi_awareness() is True
    assert calls == ["shcore:2"]

    # 3. Both V2 and shcore fail -> falls back to SetProcessDPIAware()
    calls.clear()
    windll_sys = SimpleNamespace(
        user32=SimpleNamespace(
            SetProcessDpiAwarenessContext=lambda ctx: (calls.append("v2"), 0)[1],
            SetProcessDPIAware=lambda: (calls.append("system"), 1)[1],
        ),
        shcore=SimpleNamespace(
            SetProcessDpiAwareness=lambda mode: (calls.append("shcore"), 1)[1],
        ),
    )
    monkeypatch.setattr("war3_solo_coach.capture.screen.ctypes.windll", windll_sys, raising=False)
    assert enable_windows_dpi_awareness() is True
    assert calls == ["v2", "shcore", "system"]

    # 4. All APIs fail -> returns False
    windll_fail = SimpleNamespace(
        user32=SimpleNamespace(
            SetProcessDpiAwarenessContext=lambda ctx: 0,
            SetProcessDPIAware=lambda: 0,
        ),
        shcore=SimpleNamespace(
            SetProcessDpiAwareness=lambda mode: 1,
        ),
    )
    monkeypatch.setattr("war3_solo_coach.capture.screen.ctypes.windll", windll_fail, raising=False)
    assert enable_windows_dpi_awareness() is False


# ---------------------------------------------------------------------------
# 2. WindowsScreenFrameSource Tests
# ---------------------------------------------------------------------------


def test_screen_source_converts_bgra_to_contiguous_bgr():
    # Build deterministic 4x6 BGRA image with distinct B, G, R, A values.
    bgra = np.zeros((4, 6, 4), dtype=np.uint8)
    bgra[:, :, 0] = 17  # B
    bgra[:, :, 1] = 89  # G
    bgra[:, :, 2] = 203  # R
    bgra[:, :, 3] = 255  # A
    bgra[1, 2] = [10, 20, 30, 128]

    fake_mss = _FakeMSS(shot=bgra)
    factory_calls = 0

    def make_mss() -> _FakeMSS:
        nonlocal factory_calls
        factory_calls += 1
        return fake_mss

    rect = WindowRect(
        left=50,
        top=80,
        width=6,
        height=4,
        title="Warcraft III: Reforged",
        is_foreground=True,
        is_elevated=False,
    )
    seen_keywords: list[tuple[str, ...]] = []

    def finder(keywords: tuple[str, ...]) -> WindowRect | None:
        seen_keywords.append(keywords)
        return rect

    src = WindowsScreenFrameSource(
        window_title_keywords=["Warcraft III", "War3"],
        window_finder=finder,
        mss_factory=make_mss,
        enable_dpi=False,
    )
    assert isinstance(src, FrameSource)
    # mss should be lazily instantiated on first grab()
    assert factory_calls == 0

    frame = src.grab()
    assert factory_calls == 1
    assert seen_keywords == [("Warcraft III", "War3")]
    assert fake_mss.grab_calls == [{"left": 50, "top": 80, "width": 6, "height": 4}]
    assert frame is not None
    assert frame.shape == (4, 6, 3)
    assert frame.dtype == np.uint8
    assert frame.flags["C_CONTIGUOUS"]
    assert tuple(frame[0, 0].tolist()) == (17, 89, 203)
    assert tuple(frame[1, 2].tolist()) == (10, 20, 30)
    assert src.last_window == rect
    assert src.is_war3_foreground() is True

    src.close()


def test_screen_source_handles_missing_window_and_require_foreground():
    bgra = np.full((2, 2, 4), 120, dtype=np.uint8)
    fake_mss = _FakeMSS(shot=bgra)

    windows: list[WindowRect | None] = [
        None,
        WindowRect(left=0, top=0, width=2, height=2, title="War3", is_foreground=False),
        WindowRect(left=0, top=0, width=2, height=2, title="War3", is_foreground=True),
    ]
    idx = 0

    def finder(_keywords: tuple[str, ...]) -> WindowRect | None:
        nonlocal idx
        w = windows[idx]
        idx += 1
        return w

    src = WindowsScreenFrameSource(
        window_finder=finder,
        mss_factory=lambda: fake_mss,
        enable_dpi=False,
        require_foreground=True,
    )

    # 1. Window not found / minimized
    assert src.grab() is None
    assert src.last_window is None
    assert src.is_war3_foreground() is False
    assert len(fake_mss.grab_calls) == 0

    # 2. Window found but not foreground, require_foreground=True
    assert src.grab() is None
    assert src.last_window is not None
    assert src.is_war3_foreground() is False
    assert len(fake_mss.grab_calls) == 0

    # 3. Window foreground -> captures frame
    frame = src.grab()
    assert frame is not None
    assert frame.shape == (2, 2, 3)
    assert src.is_war3_foreground() is True
    assert len(fake_mss.grab_calls) == 1


def test_screen_source_logs_elevation_uipi_warning_once(caplog: pytest.LogCaptureFixture):
    bgra = np.full((2, 2, 4), 50, dtype=np.uint8)
    fake_mss = _FakeMSS(shot=bgra)
    elevated_rect = WindowRect(
        left=0,
        top=0,
        width=2,
        height=2,
        title="Warcraft III",
        is_foreground=True,
        is_elevated=True,
    )

    src = WindowsScreenFrameSource(
        window_finder=lambda _kw: elevated_rect,
        mss_factory=lambda: fake_mss,
        enable_dpi=False,
    )

    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.capture.screen"):
        assert src.grab() is not None
        assert src.grab() is not None
        assert src.grab() is not None

    uipi_warnings = [
        rec for rec in caplog.records if "uipi" in rec.getMessage().lower() or "administrator" in rec.getMessage().lower()
    ]
    assert len(uipi_warnings) == 1


def test_screen_source_close_idempotent_and_context_manager():
    bgra = np.full((2, 2, 4), 90, dtype=np.uint8)
    fake_mss = _FakeMSS(shot=bgra)
    rect = WindowRect(left=0, top=0, width=2, height=2, title="War3", is_foreground=True)

    with WindowsScreenFrameSource(
        window_finder=lambda _kw: rect,
        mss_factory=lambda: fake_mss,
        enable_dpi=False,
    ) as src:
        assert src.grab() is not None

    assert fake_mss.close_calls == 1
    assert src.grab() is None
    # Idempotent close
    src.close()
    assert fake_mss.close_calls == 1


def test_screen_source_handles_mss_exception_gracefully(caplog: pytest.LogCaptureFixture):
    fake_mss = _FakeMSS(grab_error=RuntimeError("gdi32 BitBlt failed"))
    rect = WindowRect(left=0, top=0, width=2, height=2, title="War3", is_foreground=True)

    src = WindowsScreenFrameSource(
        window_finder=lambda _kw: rect,
        mss_factory=lambda: fake_mss,
        enable_dpi=False,
    )

    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.capture.screen"):
        assert src.grab() is None

    assert any("BitBlt" in rec.getMessage() or "capture" in rec.getMessage().lower() for rec in caplog.records)


def test_screen_source_handles_malformed_and_3ch_frames(caplog: pytest.LogCaptureFixture):
    rect = WindowRect(left=0, top=0, width=2, height=2, title="War3", is_foreground=True)

    # Empty frame -> None
    empty_mss = _FakeMSS(shot=np.zeros((0, 0, 4), dtype=np.uint8))
    src_empty = WindowsScreenFrameSource(
        window_finder=lambda _kw: rect,
        mss_factory=lambda: empty_mss,
        enable_dpi=False,
    )
    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.capture.screen"):
        assert src_empty.grab() is None

    # Unsupported 2-channel frame -> None
    bad_ch_mss = _FakeMSS(shot=np.zeros((2, 2, 2), dtype=np.uint8))
    src_bad_ch = WindowsScreenFrameSource(
        window_finder=lambda _kw: rect,
        mss_factory=lambda: bad_ch_mss,
        enable_dpi=False,
    )
    assert src_bad_ch.grab() is None

    # 3-channel non-contiguous slice -> contiguous BGR
    bgr_base = np.arange(4 * 4 * 3, dtype=np.uint8).reshape((4, 4, 3))
    non_contig = bgr_base[::2, ::2, :]
    assert not non_contig.flags["C_CONTIGUOUS"]
    bgr_mss = _FakeMSS(shot=non_contig)
    src_bgr = WindowsScreenFrameSource(
        window_finder=lambda _kw: rect,
        mss_factory=lambda: bgr_mss,
        enable_dpi=False,
    )
    out = src_bgr.grab()
    assert out is not None
    assert out.shape == (2, 2, 3)
    assert out.flags["C_CONTIGUOUS"]
    assert np.array_equal(out, non_contig)


# ---------------------------------------------------------------------------
# 3. normalize_pynput_key Tests
# ---------------------------------------------------------------------------


def test_normalize_pynput_key_variants():
    assert normalize_pynput_key("A") == "a"
    assert normalize_pynput_key("  F8 ") == "f8"
    assert normalize_pynput_key("Return") == "enter"
    assert normalize_pynput_key("Escape") == "esc"
    assert normalize_pynput_key("Key.ctrl_l") == "ctrl_l"
    assert normalize_pynput_key(_FakeKeyCode(char="A")) == "a"
    assert normalize_pynput_key(_FakeKeyCode(char="5")) == "5"
    assert normalize_pynput_key(_FakeKeyCode(char=None)) == ""
    assert normalize_pynput_key(_FakeKey(name="ctrl_l")) == "ctrl_l"
    assert normalize_pynput_key(_FakeKey(name="f8")) == "f8"
    assert normalize_pynput_key(_FakeKey(name="enter")) == "enter"
    assert normalize_pynput_key(_FakeKey(name="esc")) == "esc"
    assert normalize_pynput_key(None) == ""
    assert normalize_pynput_key("") == ""


# ---------------------------------------------------------------------------
# 4. HotkeyBridge Tests
# ---------------------------------------------------------------------------


def test_hotkey_bridge_modifier_tracking_and_qr5_emission():
    qr = QuickResponseController(QuickResponseConfig())
    emitted: list[QuickResponseEvent] = []

    bridge = HotkeyBridge(
        qr,
        foreground_checker=lambda: True,
        on_quick_response=emitted.append,
    )
    bridge.set_match_elapsed(42.5)

    # Hold ctrl_l + double-tap 5 -> ignored (control group assignment)
    assert bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=1000.0) == []
    assert bridge.handle_press(_FakeKeyCode(char="5"), now_ms=1020.0) == []
    assert bridge.handle_press(_FakeKeyCode(char="5"), now_ms=1120.0) == []
    assert emitted == []

    # Release ctrl_l + double-tap 5 -> emits QR_5 and invokes callback
    bridge.handle_release(_FakeKey(name="ctrl_l"))
    assert bridge.handle_press(_FakeKeyCode(char="5"), now_ms=1300.0) == []
    events = bridge.handle_press(_FakeKeyCode(char="5"), now_ms=1400.0)
    assert len(events) == 1
    assert events[0].signal_id == "QR_5"
    assert events[0].match_elapsed_s == 42.5
    assert emitted == events


def test_hotkey_bridge_ptt_hold_deduplicates_key_repeat_and_respects_guards():
    qr = QuickResponseController(QuickResponseConfig())
    ptt_starts = 0
    ptt_stops = 0

    def on_start() -> None:
        nonlocal ptt_starts
        ptt_starts += 1

    def on_stop() -> None:
        nonlocal ptt_stops
        ptt_stops += 1

    fg_active = True
    bridge = HotkeyBridge(
        qr,
        ptt_hotkey="v",
        foreground_checker=lambda: fg_active,
        on_ptt_start=on_start,
        on_ptt_stop=on_stop,
    )

    # Holding 'v' with OS key-repeat -> only one start and one stop
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=100.0)
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=140.0)
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=180.0)
    assert ptt_starts == 1
    assert ptt_stops == 0

    bridge.handle_release(_FakeKeyCode(char="v"))
    assert ptt_starts == 1
    assert ptt_stops == 1

    # Duplicate release does not fire duplicate stop
    bridge.handle_release(_FakeKeyCode(char="v"))
    assert ptt_stops == 1

    # Ignored when foreground_active=False
    fg_active = False
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=300.0)
    bridge.handle_release(_FakeKeyCode(char="v"))
    assert ptt_starts == 1
    assert ptt_stops == 1

    # Ignored when modifier is held
    fg_active = True
    bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=400.0)
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=420.0)
    bridge.handle_release(_FakeKeyCode(char="v"))
    bridge.handle_release(_FakeKey(name="ctrl_l"))
    assert ptt_starts == 1
    assert ptt_stops == 1

    # Ignored when in_chat=True (Enter toggles chat on, Esc closes chat)
    bridge.handle_press(_FakeKey(name="enter"), now_ms=500.0)
    assert qr.in_chat is True
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=520.0)
    bridge.handle_release(_FakeKeyCode(char="v"))
    assert ptt_starts == 1
    assert ptt_stops == 1

    # Exit chat -> works again
    bridge.handle_press(_FakeKey(name="esc"), now_ms=600.0)
    assert qr.in_chat is False
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=620.0)
    bridge.handle_release(_FakeKeyCode(char="v"))
    assert ptt_starts == 2
    assert ptt_stops == 2


def test_hotkey_bridge_scout_hotkey_and_guards():
    qr = QuickResponseController(QuickResponseConfig())
    scout_calls = 0

    def on_scout() -> None:
        nonlocal scout_calls
        scout_calls += 1

    fg_active = True
    bridge = HotkeyBridge(
        qr,
        scout_hotkey="f8",
        foreground_checker=lambda: fg_active,
        on_scout=on_scout,
    )

    # Fires when foreground, no modifiers, not in chat
    bridge.handle_press(_FakeKey(name="f8"), now_ms=100.0)
    assert scout_calls == 1

    # Ignored in background
    fg_active = False
    bridge.handle_press(_FakeKey(name="f8"), now_ms=200.0)
    assert scout_calls == 1

    # Ignored with modifier held
    fg_active = True
    bridge.handle_press(_FakeKey(name="alt_l"), now_ms=300.0)
    bridge.handle_press(_FakeKey(name="f8"), now_ms=320.0)
    bridge.handle_release(_FakeKey(name="alt_l"))
    assert scout_calls == 1

    # Ignored in chat
    bridge.handle_press(_FakeKey(name="enter"), now_ms=400.0)
    assert qr.in_chat is True
    bridge.handle_press(_FakeKey(name="f8"), now_ms=420.0)
    assert scout_calls == 1


def test_hotkey_bridge_poll_dispatches_settled_qr_a():
    qr = QuickResponseController(QuickResponseConfig())
    emitted: list[QuickResponseEvent] = []

    bridge = HotkeyBridge(
        qr,
        foreground_checker=lambda: True,
        on_quick_response=emitted.append,
    )
    bridge.set_match_elapsed(95.0)

    # Double-tap 'a' enters settling window (120 ms default)
    assert bridge.handle_press(_FakeKeyCode(char="a"), now_ms=1000.0) == []
    assert bridge.handle_press(_FakeKeyCode(char="a"), now_ms=1100.0) == []
    assert emitted == []

    # Poll before settle -> nothing yet
    assert bridge.poll(now_ms=1180.0) == []
    assert emitted == []

    # Poll after settle -> emits QR_A and dispatches callback
    settled = bridge.poll(now_ms=1250.0)
    assert len(settled) == 1
    assert settled[0].signal_id == "QR_A"
    assert settled[0].semantic_action == "scout_snapshot"
    assert settled[0].match_elapsed_s == 95.0
    assert emitted == settled


def test_hotkey_bridge_reset_clears_state_and_callback_errors_do_not_crash(
    caplog: pytest.LogCaptureFixture,
):
    qr = QuickResponseController(QuickResponseConfig())
    ptt_stops = 0

    def bad_qr_callback(_ev: QuickResponseEvent) -> None:
        raise RuntimeError("boom in callback")

    def on_stop() -> None:
        nonlocal ptt_stops
        ptt_stops += 1

    bridge = HotkeyBridge(
        qr,
        foreground_checker=lambda: True,
        on_quick_response=bad_qr_callback,
        on_ptt_stop=on_stop,
    )

    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.voice.hotkeys"):
        bridge.handle_press("5", now_ms=100.0)
        events = bridge.handle_press("5", now_ms=200.0)
        assert len(events) == 1
        assert events[0].signal_id == "QR_5"
    assert any("boom in callback" in rec.getMessage() for rec in caplog.records)

    # Hold modifier + PTT + open chat, then reset
    bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=300.0)
    bridge.handle_release(_FakeKey(name="ctrl_l"))
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=320.0)
    bridge.handle_press(_FakeKey(name="shift_l"), now_ms=340.0)
    bridge.handle_press(_FakeKey(name="enter"), now_ms=360.0)
    assert qr.in_chat is True

    bridge.reset()
    assert qr.in_chat is False
    assert ptt_stops == 1


# ---------------------------------------------------------------------------
# 5. GlobalHotkeyListener Tests
# ---------------------------------------------------------------------------


def test_global_hotkey_listener_start_stop_and_context_manager():
    qr = QuickResponseController(QuickResponseConfig())
    emitted: list[QuickResponseEvent] = []
    bridge = HotkeyBridge(qr, foreground_checker=lambda: True, on_quick_response=emitted.append)

    created: list[_FakePynputListener] = []

    def factory(*, on_press: Any, on_release: Any) -> _FakePynputListener:
        inst = _FakePynputListener(on_press=on_press, on_release=on_release)
        created.append(inst)
        return inst

    listener = GlobalHotkeyListener(bridge, listener_factory=factory)
    assert listener.start() is True
    assert len(created) == 1
    assert created[0].started is True
    assert created[0].daemon is True

    # Calling start() again is idempotent
    assert listener.start() is True
    assert len(created) == 1

    # Listener callbacks wire directly into HotkeyBridge
    created[0].on_press(_FakeKeyCode(char="6"))
    created[0].on_release(_FakeKeyCode(char="6"))

    listener.stop()
    assert created[0].stopped is True
    assert created[0].joined is True
    # Stop is idempotent
    listener.stop()
    assert created[0].stop_calls == 1

    # Context manager starts and stops cleanly
    with GlobalHotkeyListener(bridge, listener_factory=factory) as ctx_listener:
        assert ctx_listener.is_running is True
    assert created[1].started is True
    assert created[1].stopped is True


def test_global_hotkey_listener_graceful_failure_on_headless_env(
    caplog: pytest.LogCaptureFixture,
):
    qr = QuickResponseController(QuickResponseConfig())
    bridge = HotkeyBridge(qr)

    def broken_factory(*, on_press: Any, on_release: Any) -> Any:
        raise OSError("failed to acquire X connection: Can't connect to display")

    listener = GlobalHotkeyListener(bridge, listener_factory=broken_factory)
    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.voice.hotkeys"):
        assert listener.start() is False
    assert listener.is_running is False
    assert any("X connection" in rec.getMessage() or "unavailable" in rec.getMessage().lower() for rec in caplog.records)
    # Safe to call stop even if start failed
    listener.stop()

    def import_error_factory(*, on_press: Any, on_release: Any) -> Any:
        raise ImportError("No module named 'pynput'")

    listener2 = GlobalHotkeyListener(bridge, listener_factory=import_error_factory)
    assert listener2.start() is False
    assert listener2.is_running is False


def test_hotkey_bridge_uses_injected_clock_and_validates_elapsed():
    qr = QuickResponseController(QuickResponseConfig())
    now = [1000.0]
    emitted: list[QuickResponseEvent] = []
    bridge = HotkeyBridge(
        qr,
        foreground_checker=lambda: True,
        on_quick_response=emitted.append,
        clock_ms=lambda: now[0],
    )

    with pytest.raises(ValueError):
        bridge.set_match_elapsed(-1.0)
    with pytest.raises(ValueError):
        bridge.set_match_elapsed(float("nan"))

    bridge.set_match_elapsed(12.0)
    bridge.handle_press("a")
    now[0] = 1100.0
    bridge.handle_press("a")
    now[0] = 1250.0
    settled = bridge.poll()
    assert len(settled) == 1
    assert settled[0].signal_id == "QR_A"
    assert emitted == settled


def test_global_hotkey_listener_pynput_18_two_arg_callbacks_and_bool_timestamp_guard():
    qr = QuickResponseController(QuickResponseConfig())
    now = [2000.0]
    emitted: list[QuickResponseEvent] = []
    ptt_events: list[str] = []

    bridge = HotkeyBridge(
        qr,
        foreground_checker=lambda: True,
        on_quick_response=emitted.append,
        on_ptt_start=lambda: ptt_events.append("start"),
        on_ptt_stop=lambda: ptt_events.append("stop"),
        clock_ms=lambda: now[0],
    )

    # Reject bool timestamps so pynput's injected=False can never masquerade as now_ms=0.0
    with pytest.raises((TypeError, ValueError)):
        bridge.handle_press("5", now_ms=False)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        bridge.poll(now_ms=True)  # type: ignore[arg-type]

    created: list[_FakePynputListener] = []

    def factory(*, on_press: Any, on_release: Any) -> _FakePynputListener:
        inst = _FakePynputListener(on_press=on_press, on_release=on_release)
        created.append(inst)
        return inst

    with GlobalHotkeyListener(bridge, listener_factory=factory):
        raw_listener = created[0]
        # pynput 1.8.x invokes on_press(key, injected) and on_release(key, injected)
        assert raw_listener.on_press(_FakeKeyCode(char="5"), False) is None
        assert raw_listener.on_release(_FakeKeyCode(char="5"), False) is None
        now[0] = 2120.0
        assert raw_listener.on_press(_FakeKeyCode(char="5"), False) is None
        assert raw_listener.on_release(_FakeKeyCode(char="5"), False) is None

        # Verify PTT press/release with 2-arg signature too
        assert raw_listener.on_press(_FakeKeyCode(char="v"), False) is None
        assert raw_listener.on_release(_FakeKeyCode(char="v"), False) is None

    assert len(emitted) == 1
    assert emitted[0].signal_id == "QR_5"
    assert ptt_events == ["start", "stop"]


# ---------------------------------------------------------------------------
# 6. Review Hardening & Edge-Case Tests
# ---------------------------------------------------------------------------


def test_normalize_pynput_key_vk_and_ctrl_shift_numpad_x11():
    # Windows Ctrl+V -> vk=86, char='\x16'
    assert normalize_pynput_key(_FakeKeyCode(char="\x16", vk=86)) == "v"
    # Windows Ctrl+5 -> vk=53, char=None
    assert normalize_pynput_key(_FakeKeyCode(char=None, vk=53)) == "5"
    # Windows Shift+5 -> vk=53, char='%'
    assert normalize_pynput_key(_FakeKeyCode(char="%", vk=53)) == "5"
    # Linux X11 'a' -> char='a', vk=97 (must stay 'a', NOT Win32 numpad_1!)
    assert normalize_pynput_key(_FakeKeyCode(char="a", vk=97)) == "a"
    # Win32 numpad 0..9 when char is None or control char
    assert normalize_pynput_key(_FakeKeyCode(char=None, vk=96)) == "numpad_0"
    assert normalize_pynput_key(_FakeKeyCode(char=None, vk=97)) == "numpad_1"
    assert normalize_pynput_key(_FakeKeyCode(char=None, vk=105)) == "numpad_9"
    # Win32 F-keys when char is None or control char
    assert normalize_pynput_key(_FakeKeyCode(char=None, vk=0x70)) == "f1"
    assert normalize_pynput_key(_FakeKeyCode(char="\x00", vk=0x77)) == "f8"
    assert normalize_pynput_key(_FakeKeyCode(char=None, vk=0x87)) == "f24"
    # Control-only char without mapped vk -> empty
    assert normalize_pynput_key(_FakeKeyCode(char="\x16", vk=None)) == ""
    assert normalize_pynput_key(_FakeKeyCode(char="\x7f", vk=None)) == ""


def test_hotkey_bridge_ctrl_v_release_ctrl_5_shift_5_and_cmd_modifier():
    qr = QuickResponseController(QuickResponseConfig())
    emitted: list[QuickResponseEvent] = []
    ptt_events: list[str] = []

    bridge = HotkeyBridge(
        qr,
        ptt_hotkey="v",
        foreground_checker=lambda: True,
        on_quick_response=emitted.append,
        on_ptt_start=lambda: ptt_events.append("start"),
        on_ptt_stop=lambda: ptt_events.append("stop"),
    )

    # Hold 'v' -> press Ctrl -> release 'v' (Windows emits char='\x16', vk=86): PTT stops cleanly!
    bridge.handle_press(_FakeKeyCode(char="v", vk=86), now_ms=100.0)
    assert bridge.ptt_held is True
    bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=110.0)
    bridge.handle_release(_FakeKeyCode(char="\x16", vk=86))
    assert bridge.ptt_held is False
    assert ptt_events == ["start", "stop"]
    bridge.handle_release(_FakeKey(name="ctrl_l"))

    # Tap '5', then Ctrl+5 (char=None, vk=53) clears pending tap -> releasing Ctrl and tapping '5' once must NOT fire QR_5!
    assert bridge.handle_press(_FakeKeyCode(char="5", vk=53), now_ms=500.0) == []
    assert bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=540.0) == []
    assert bridge.handle_press(_FakeKeyCode(char=None, vk=53), now_ms=560.0) == []
    bridge.handle_release(_FakeKey(name="ctrl_l"))
    assert bridge.handle_press(_FakeKeyCode(char="5", vk=53), now_ms=620.0) == []
    assert emitted == []

    # Shift+5 (char='%', vk=53) while shift held is ignored
    assert bridge.handle_press(_FakeKey(name="shift_l"), now_ms=800.0) == []
    assert bridge.handle_press(_FakeKeyCode(char="%", vk=53), now_ms=820.0) == []
    assert bridge.handle_press(_FakeKeyCode(char="%", vk=53), now_ms=900.0) == []
    bridge.handle_release(_FakeKey(name="shift_l"))
    assert emitted == []

    # cmd_l is tracked as a modifier and suppresses PTT
    bridge.handle_press(_FakeKey(name="cmd_l"), now_ms=1000.0)
    assert "cmd_l" in bridge.held_modifiers
    bridge.handle_press(_FakeKeyCode(char="v", vk=86), now_ms=1020.0)
    assert bridge.ptt_held is False
    bridge.handle_release(_FakeKey(name="cmd_l"))
    assert bridge.held_modifiers == frozenset()


def test_hotkey_bridge_focus_loss_clears_stuck_modifiers_ptt_and_scout():
    qr = QuickResponseController(QuickResponseConfig())
    ptt_events: list[str] = []
    scout_calls = 0
    fg_active = True

    def on_scout() -> None:
        nonlocal scout_calls
        scout_calls += 1

    bridge = HotkeyBridge(
        qr,
        ptt_hotkey="v",
        scout_hotkey="f8",
        foreground_checker=lambda: fg_active,
        on_ptt_start=lambda: ptt_events.append("start"),
        on_ptt_stop=lambda: ptt_events.append("stop"),
        on_scout=on_scout,
    )

    # 1. Focus loss cleaned up via poll()
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=100.0)
    bridge.handle_press(_FakeKey(name="alt_l"), now_ms=120.0)
    assert bridge.ptt_held is True
    assert bridge.held_modifiers == frozenset({"alt_l"})

    fg_active = False
    bridge.poll(now_ms=200.0)
    assert bridge.ptt_held is False
    assert bridge.held_modifiers == frozenset()
    assert ptt_events == ["start", "stop"]

    # Modifier press while not foreground is NOT recorded
    bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=220.0)
    assert bridge.held_modifiers == frozenset()

    # 2. Focus loss cleaned up via handle_press() (modifier or regular key)
    fg_active = True
    bridge.handle_press(_FakeKeyCode(char="v"), now_ms=300.0)
    bridge.handle_press(_FakeKey(name="f8"), now_ms=310.0)
    bridge.handle_press(_FakeKey(name="shift_l"), now_ms=320.0)
    assert bridge.ptt_held is True
    assert bridge.scout_held is True
    assert scout_calls == 1

    fg_active = False
    bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=400.0)
    assert bridge.ptt_held is False
    assert bridge.scout_held is False
    assert bridge.held_modifiers == frozenset()
    assert ptt_events == ["start", "stop", "start", "stop"]


def test_hotkey_bridge_open_question_properties_and_scout_repeat_dedupe():
    qr = QuickResponseController(QuickResponseConfig())
    emitted: list[QuickResponseEvent] = []
    scout_calls = 0

    def on_scout() -> None:
        nonlocal scout_calls
        scout_calls += 1

    bridge = HotkeyBridge(
        qr,
        scout_hotkey="f8",
        foreground_checker=lambda: True,
        on_quick_response=emitted.append,
        on_scout=on_scout,
    )

    # Scout OS key-repeat deduplication
    bridge.handle_press(_FakeKey(name="f8"), now_ms=100.0)
    bridge.handle_press(_FakeKey(name="f8"), now_ms=140.0)
    bridge.handle_press(_FakeKey(name="f8"), now_ms=180.0)
    assert scout_calls == 1
    assert bridge.scout_held is True
    bridge.handle_release(_FakeKey(name="f8"))
    assert bridge.scout_held is False
    bridge.handle_press(_FakeKey(name="f8"), now_ms=220.0)
    assert scout_calls == 2

    # Locked open_question & read-only properties
    assert bridge.mode == "idle"
    assert bridge.active_question_id is None
    assert bridge.in_chat is False

    bridge.open_question("q_scout_expand", now_ms=500.0, default_assumption="no_expand")
    assert bridge.mode == "awaiting_answer"
    assert bridge.active_question_id == "q_scout_expand"

    bridge.handle_press(_FakeKeyCode(char="5"), now_ms=600.0)
    events = bridge.handle_press(_FakeKeyCode(char="5"), now_ms=700.0)
    assert len(events) == 1
    assert events[0].mode == "awaiting_answer"
    assert events[0].question_id == "q_scout_expand"
    assert events[0].semantic_action == "answer_a_yes"
    assert bridge.mode == "idle"
    assert bridge.active_question_id is None
    assert emitted == events

    # Chat toggle reflected via locked in_chat property
    bridge.handle_press(_FakeKey(name="enter"), now_ms=800.0)
    assert bridge.in_chat is True
    bridge.handle_press(_FakeKey(name="esc"), now_ms=850.0)
    assert bridge.in_chat is False


def test_hotkey_bridge_multithreaded_concurrency():
    import threading

    qr = QuickResponseController(QuickResponseConfig())
    bridge = HotkeyBridge(qr, foreground_checker=lambda: True)
    errors: list[BaseException] = []

    def press_worker() -> None:
        try:
            for i in range(100):
                t = 1000.0 + i * 50.0
                bridge.handle_press(_FakeKey(name="ctrl_l"), now_ms=t)
                bridge.handle_press(_FakeKeyCode(char="5", vk=53), now_ms=t + 10.0)
                bridge.handle_release(_FakeKey(name="ctrl_l"))
                bridge.handle_press(_FakeKeyCode(char="v", vk=86), now_ms=t + 20.0)
                bridge.handle_release(_FakeKeyCode(char="v", vk=86))
        except BaseException as exc:
            errors.append(exc)

    def poll_worker() -> None:
        try:
            for i in range(100):
                bridge.set_match_elapsed(float(i))
                bridge.poll(now_ms=1000.0 + i * 50.0)
                _ = bridge.in_chat
                _ = bridge.mode
                _ = bridge.active_question_id
                if i % 25 == 0:
                    bridge.open_question(f"q_{i}", now_ms=1000.0 + i * 50.0)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=press_worker)
    t2 = threading.Thread(target=poll_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert errors == []


def test_global_hotkey_listener_callback_exception_resilience_and_dead_restart(
    caplog: pytest.LogCaptureFixture,
):
    class _BrokenBridge:
        def handle_press(self, _key: Any) -> None:
            raise RuntimeError("press explosion")

        def handle_release(self, _key: Any) -> None:
            raise RuntimeError("release explosion")

    created: list[_FakePynputListener] = []

    def factory(*, on_press: Any, on_release: Any) -> _FakePynputListener:
        inst = _FakePynputListener(on_press=on_press, on_release=on_release)
        created.append(inst)
        return inst

    listener = GlobalHotkeyListener(_BrokenBridge(), listener_factory=factory)  # type: ignore[arg-type]
    assert listener.start() is True
    assert listener.is_running is True

    # Exceptions inside handle_press / handle_release are caught and return None
    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.voice.hotkeys"):
        assert created[0].on_press(_FakeKeyCode(char="5"), False) is None
        assert created[0].on_release(_FakeKeyCode(char="5"), False) is None
    assert any("press explosion" in rec.getMessage() for rec in caplog.records)
    assert any("release explosion" in rec.getMessage() for rec in caplog.records)

    # Simulate underlying listener thread dying unexpectedly -> is_running is False & start() restarts!
    created[0].alive = False
    assert listener.is_running is False
    assert listener.start() is True
    assert len(created) == 2
    assert listener.is_running is True
    listener.stop()


def test_screen_capture_negative_multimonitor_e_accessdenied_and_mss_recovery(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    from types import SimpleNamespace

    # 1. Negative multi-monitor coordinates
    neg_rect = WindowRect(left=-1920, top=-120, width=1920, height=1080, title="War3", is_foreground=True)
    assert neg_rect.to_mss_monitor() == {"left": -1920, "top": -120, "width": 1920, "height": 1080}

    # 2. enable_windows_dpi_awareness accepts both signed and unsigned E_ACCESSDENIED
    monkeypatch.setattr("war3_solo_coach.capture.screen.sys.platform", "win32")
    for hr_val in (-2147024891, 0x80070005):
        windll_access_denied = SimpleNamespace(
            user32=SimpleNamespace(SetProcessDpiAwarenessContext=lambda _ctx: 0),
            shcore=SimpleNamespace(SetProcessDpiAwareness=lambda _mode, v=hr_val: v),
        )
        monkeypatch.setattr("war3_solo_coach.capture.screen.ctypes.windll", windll_access_denied, raising=False)
        assert enable_windows_dpi_awareness() is True

    # 3. window_finder exception clears last_window and returns None
    def exploding_finder(_kw: tuple[str, ...]) -> WindowRect | None:
        raise OSError("desktop unavailable")

    src_err = WindowsScreenFrameSource(window_finder=exploding_finder, enable_dpi=False)
    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.capture.screen"):
        assert src_err.grab() is None
    assert src_err.last_window is None

    # 4. mss recovery after grab() error: failing mss is closed & replaced on next grab()
    good_bgra = np.full((2, 3, 4), 77, dtype=np.uint8)
    first_mss = _FakeMSS(grab_error=RuntimeError("UAC switch"))
    second_mss = _FakeMSS(shot=good_bgra)
    instances = [first_mss, second_mss]
    created_count = 0

    def recovering_factory() -> _FakeMSS:
        nonlocal created_count
        inst = instances[created_count]
        created_count += 1
        return inst

    src_rec = WindowsScreenFrameSource(
        window_finder=lambda _kw: neg_rect,
        mss_factory=recovering_factory,
        enable_dpi=False,
    )
    assert src_rec.grab() is None
    assert first_mss.close_calls == 1
    assert created_count == 1

    recovered = src_rec.grab()
    assert created_count == 2
    assert recovered is not None
    assert recovered.shape == (2, 3, 3)
    src_rec.close()
    assert second_mss.close_calls == 1


def test_check_window_elevated_uipi_open_process_token_and_foreground_preference(
    monkeypatch: pytest.MonkeyPatch,
):
    import ctypes
    from types import SimpleNamespace
    from war3_solo_coach.capture.screen import _check_window_elevated, find_war3_window

    class _FakeWintypes:
        DWORD = ctypes.c_uint32
        HANDLE = ctypes.c_void_p

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    last_error = [0]
    monkeypatch.setattr("war3_solo_coach.capture.screen._get_last_error", lambda: last_error[0])
    monkeypatch.setattr("war3_solo_coach.capture.screen._set_last_error", lambda code: last_error.__setitem__(0, code))

    closed_handles: list[int] = []
    user32 = SimpleNamespace(
        GetWindowThreadProcessId=lambda _hwnd, pid_ptr: (
            ctypes.cast(pid_ptr, ctypes.POINTER(ctypes.c_uint32)).__setitem__(0, 4242),
            1,
        )[1]
    )
    kernel32 = SimpleNamespace(
        OpenProcess=lambda _access, _inherit, _pid: 1001,
        GetCurrentProcess=lambda: 9999,
        CloseHandle=lambda h: (closed_handles.append(int(h.value if hasattr(h, "value") else h)), 1)[1],
    )

    def open_process_token(proc: Any, _access: int, token_ptr: Any) -> int:
        if proc == 1001:
            # Target process token denied under UIPI
            last_error[0] = 5
            return 0
        # Current process token opens cleanly
        ctypes.cast(token_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 2002
        return 1

    def get_token_info(_token: Any, _cls: int, buf_ptr: Any, _size: int, _ret_ptr: Any) -> int:
        # Current process is NOT elevated (0)
        ctypes.cast(buf_ptr, ctypes.POINTER(ctypes.c_uint32))[0] = 0
        return 1

    advapi32 = SimpleNamespace(
        OpenProcessToken=open_process_token,
        GetTokenInformation=get_token_info,
    )

    assert _check_window_elevated(123, user32, kernel32, advapi32, _FakeWintypes) is True
    assert 1001 in closed_handles
    assert 2002 in closed_handles

    # Foreground preference in find_war3_window(): browser tab appears first, foreground War3 second
    windows = [
        (10, "Warcraft III Guide - Chrome", (0, 0, 1280, 720), (10, 20)),
        (20, "Warcraft III", (0, 0, 1920, 1080), (0, 0)),
    ]
    win_map = {hwnd: (title, rect, origin) for hwnd, title, rect, origin in windows}

    def fake_enum(cb: Any, _lparam: int) -> int:
        for hwnd, *_ in windows:
            if not cb(hwnd, 0):
                break
        return 1

    def fake_get_text(hwnd: int, buf: Any, _n: int) -> int:
        title = win_map[hwnd][0]
        buf.value = title
        return len(title)

    def fake_client_rect(hwnd: int, rect_ptr: Any) -> int:
        l, t, r, b = win_map[hwnd][1]
        rect = ctypes.cast(rect_ptr, ctypes.POINTER(_FakeWintypes.RECT)).contents
        rect.left, rect.top, rect.right, rect.bottom = l, t, r, b
        return 1

    def fake_client_to_screen(hwnd: int, pt_ptr: Any) -> int:
        x, y = win_map[hwnd][2]
        pt = ctypes.cast(pt_ptr, ctypes.POINTER(_FakeWintypes.POINT)).contents
        pt.x, pt.y = x, y
        return 1

    fake_user32 = SimpleNamespace(
        EnumWindows=fake_enum,
        IsWindowVisible=lambda _h: True,
        IsIconic=lambda _h: False,
        GetWindowTextLengthW=lambda h: len(win_map[h][0]),
        GetWindowTextW=fake_get_text,
        GetClientRect=fake_client_rect,
        ClientToScreen=fake_client_to_screen,
        GetForegroundWindow=lambda: 20,
        GetWindowThreadProcessId=lambda _h, _p: 0,
    )
    monkeypatch.setattr("war3_solo_coach.capture.screen.sys.platform", "win32")
    monkeypatch.setattr(
        "war3_solo_coach.capture.screen._get_win32_bindings",
        lambda: (fake_user32, kernel32, advapi32, lambda fn: fn, _FakeWintypes),
    )

    matched = find_war3_window(["Warcraft III", "War3"])
    assert matched is not None
    assert matched.title == "Warcraft III"
    assert matched.is_foreground is True
    assert matched.width == 1920
    assert matched.height == 1080
