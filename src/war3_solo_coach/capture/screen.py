from __future__ import annotations

import ctypes
import logging
import sys
import threading
from collections.abc import Callable
from types import TracebackType
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
_PROCESS_PER_MONITOR_DPI_AWARE = 2
_E_ACCESSDENIED_SIGNED = -2147024891  # 0x80070005 as signed 32-bit HRESULT
_E_ACCESSDENIED_UNSIGNED = 0x80070005
_ERROR_ACCESS_DENIED = 5
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20

_win32_bindings_lock = threading.Lock()
_win32_bindings: tuple[Any, Any, Any, Any, Any] | None = None


class WindowRect(BaseModel):
    """Screen coordinates and metadata for a located Warcraft III client window."""

    model_config = ConfigDict(extra="forbid")

    left: int
    top: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    title: str = ""
    is_foreground: bool = False
    is_elevated: bool | None = None

    def to_mss_monitor(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


def enable_windows_dpi_awareness() -> bool:
    """Enable Windows DPI awareness (Per-Monitor V2 -> Per-Monitor -> System)."""
    if sys.platform != "win32":
        return False

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        logger.debug("ctypes.windll unavailable; cannot enable Windows DPI awareness")
        return False

    # 1. Windows 10 1703+: Per-Monitor V2
    try:
        fn = windll.user32.SetProcessDpiAwarenessContext
        if bool(fn(ctypes.c_void_p(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2))):
            return True
    except (AttributeError, OSError, ValueError) as exc:
        logger.debug("SetProcessDpiAwarenessContext unavailable: %s", exc)

    # 2. Windows 8.1+: Per-Monitor DPI aware
    try:
        hr = int(windll.shcore.SetProcessDpiAwareness(_PROCESS_PER_MONITOR_DPI_AWARE))
        if hr in (0, _E_ACCESSDENIED_SIGNED, _E_ACCESSDENIED_UNSIGNED):
            return True
    except (AttributeError, OSError, ValueError) as exc:
        logger.debug("SetProcessDpiAwareness unavailable: %s", exc)

    # 3. Windows Vista+: System DPI aware
    try:
        if bool(windll.user32.SetProcessDPIAware()):
            return True
    except (AttributeError, OSError, ValueError) as exc:
        logger.debug("SetProcessDPIAware unavailable: %s", exc)

    logger.debug("Failed to enable Windows DPI awareness via all Win32 APIs")
    return False


def _get_win32_bindings() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily load and cache configured Win32 DLL bindings once per process."""
    global _win32_bindings
    if _win32_bindings is not None:
        return _win32_bindings

    with _win32_bindings_lock:
        if _win32_bindings is not None:
            return _win32_bindings

        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

        wnd_enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        user32.EnumWindows.argtypes = [wnd_enum_proc, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        user32.ClientToScreen.restype = wintypes.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE

        advapi32.OpenProcessToken.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.HANDLE),
        ]
        advapi32.OpenProcessToken.restype = wintypes.BOOL
        advapi32.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        advapi32.GetTokenInformation.restype = wintypes.BOOL

        _win32_bindings = (user32, kernel32, advapi32, wnd_enum_proc, wintypes)
        return _win32_bindings


def _get_last_error() -> int:
    get_err = getattr(ctypes, "get_last_error", None)
    return int(get_err()) if callable(get_err) else 0


def _set_last_error(code: int) -> None:
    set_err = getattr(ctypes, "set_last_error", None)
    if callable(set_err):
        set_err(code)


def _is_process_handle_elevated(
    process_handle: Any,
    advapi32: Any,
    kernel32: Any,
    wintypes: Any,
) -> tuple[bool | None, int]:
    token = wintypes.HANDLE()
    _set_last_error(0)
    if not advapi32.OpenProcessToken(process_handle, _TOKEN_QUERY, ctypes.byref(token)):
        return None, _get_last_error()
    try:
        elevation = wintypes.DWORD(0)
        returned_len = wintypes.DWORD(0)
        _set_last_error(0)
        ok = advapi32.GetTokenInformation(
            token,
            _TOKEN_ELEVATION,
            ctypes.byref(elevation),
            ctypes.sizeof(elevation),
            ctypes.byref(returned_len),
        )
        if not ok:
            return None, _get_last_error()
        return bool(elevation.value), 0
    finally:
        kernel32.CloseHandle(token)


def _check_window_elevated(
    hwnd: Any,
    user32: Any,
    kernel32: Any,
    advapi32: Any,
    wintypes: Any,
) -> bool | None:
    try:
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return None

        _set_last_error(0)
        proc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not proc:
            if _get_last_error() == _ERROR_ACCESS_DENIED:
                self_elevated, _ = _is_process_handle_elevated(
                    kernel32.GetCurrentProcess(),
                    advapi32,
                    kernel32,
                    wintypes,
                )
                if self_elevated is False:
                    return True
            return None
        try:
            target_elevated, err = _is_process_handle_elevated(proc, advapi32, kernel32, wintypes)
            if target_elevated is not None:
                return target_elevated
            if err == _ERROR_ACCESS_DENIED:
                self_elevated, _ = _is_process_handle_elevated(
                    kernel32.GetCurrentProcess(),
                    advapi32,
                    kernel32,
                    wintypes,
                )
                if self_elevated is False:
                    return True
            return None
        finally:
            kernel32.CloseHandle(proc)
    except Exception as exc:
        logger.debug("Best-effort elevation check failed: %s", exc)
        return None


def find_war3_window(keywords: list[str] | tuple[str, ...]) -> WindowRect | None:
    """Locate a visible, non-minimized top-level window matching any title keyword (preferring foreground)."""
    if sys.platform != "win32" or not keywords:
        return None

    lowered_keywords = tuple(kw.strip().lower() for kw in keywords if isinstance(kw, str) and kw.strip())
    if not lowered_keywords:
        return None

    try:
        user32, kernel32, advapi32, wnd_enum_proc, wintypes = _get_win32_bindings()

        fg_hwnd = user32.GetForegroundWindow()
        foreground_match: WindowRect | None = None
        fallback_match: WindowRect | None = None

        def _enum_callback(hwnd: int, _lparam: int) -> bool:
            nonlocal foreground_match, fallback_match
            if not user32.IsWindowVisible(hwnd):
                return True
            if user32.IsIconic(hwnd):
                return True

            title_len = user32.GetWindowTextLengthW(hwnd)
            if title_len <= 0:
                return True
            buf = ctypes.create_unicode_buffer(title_len + 1)
            user32.GetWindowTextW(hwnd, buf, title_len + 1)
            title = buf.value
            title_lower = title.lower()
            if not any(kw in title_lower for kw in lowered_keywords):
                return True

            is_fg = bool(hwnd == fg_hwnd)
            if not is_fg and fallback_match is not None:
                return True

            rect = wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return True
            width = int(rect.right - rect.left)
            height = int(rect.bottom - rect.top)
            if width <= 0 or height <= 0:
                return True

            origin = wintypes.POINT(rect.left, rect.top)
            if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                return True

            is_elevated = _check_window_elevated(hwnd, user32, kernel32, advapi32, wintypes)
            candidate = WindowRect(
                left=int(origin.x),
                top=int(origin.y),
                width=width,
                height=height,
                title=title,
                is_foreground=is_fg,
                is_elevated=is_elevated,
            )
            if is_fg:
                foreground_match = candidate
                return False
            fallback_match = candidate
            return True

        user32.EnumWindows(wnd_enum_proc(_enum_callback), 0)
        return foreground_match if foreground_match is not None else fallback_match
    except Exception as exc:
        logger.warning("Failed to enumerate Windows desktop windows: %s", exc)
        return None


class WindowsScreenFrameSource:
    """DPI-aware Windows screen capture source backed by mss."""

    def __init__(
        self,
        window_title_keywords: list[str] | tuple[str, ...] = ("Warcraft III", "War3"),
        *,
        window_finder: Callable[[tuple[str, ...]], WindowRect | None] | None = None,
        mss_factory: Callable[[], Any] | None = None,
        enable_dpi: bool = True,
        require_foreground: bool = False,
    ) -> None:
        self._keywords: tuple[str, ...] = tuple(window_title_keywords)
        self._window_finder: Callable[[tuple[str, ...]], WindowRect | None] = (
            window_finder if window_finder is not None else find_war3_window
        )
        self._mss_factory: Callable[[], Any] | None = mss_factory
        self._require_foreground: bool = bool(require_foreground)

        self._lock = threading.Lock()
        self._sct: Any | None = None
        self._last_window: WindowRect | None = None
        self._warned_elevation: bool = False
        self._closed: bool = False

        if enable_dpi:
            enable_windows_dpi_awareness()

    @property
    def last_window(self) -> WindowRect | None:
        with self._lock:
            return self._last_window

    def is_war3_foreground(self) -> bool:
        with self._lock:
            return bool(self._last_window and self._last_window.is_foreground)

    def _create_sct(self) -> Any:
        if self._mss_factory is not None:
            return self._mss_factory()
        import mss

        return mss.mss()

    @staticmethod
    def _safe_close_sct(sct: Any) -> None:
        try:
            sct.close()
        except Exception as exc:
            logger.debug("Ignoring error while closing mss instance: %s", exc)

    def grab(self) -> np.ndarray | None:
        with self._lock:
            if self._closed:
                return None

        try:
            window = self._window_finder(self._keywords)
        except Exception as exc:
            logger.warning("Failed to locate Warcraft III window: %s", exc)
            with self._lock:
                self._last_window = None
            return None

        warn_title: str | None = None
        with self._lock:
            if self._closed:
                return None
            self._last_window = window
            if window is not None and window.is_elevated is True and not self._warned_elevation:
                self._warned_elevation = True
                warn_title = window.title

        if warn_title is not None:
            logger.warning(
                "Warcraft III window %r appears to run as Administrator; "
                "global hotkeys may be blocked by Windows UIPI. "
                "Run War3 Coach as Administrator or run Warcraft III non-elevated.",
                warn_title,
            )

        if window is None:
            return None

        if self._require_foreground and not window.is_foreground:
            return None

        monitor = window.to_mss_monitor()
        with self._lock:
            if self._closed:
                return None
            sct: Any | None = None
            try:
                if self._sct is None:
                    created = self._create_sct()
                    if self._closed:
                        self._safe_close_sct(created)
                        return None
                    self._sct = created
                sct = self._sct
                shot = sct.grab(monitor)
                arr = np.asarray(shot, dtype=np.uint8)
            except Exception as exc:
                logger.warning("Screen capture failed for region %s: %s", monitor, exc)
                if sct is not None and self._sct is sct:
                    self._sct = None
                if sct is not None:
                    self._safe_close_sct(sct)
                return None

        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            logger.warning("Screen capture returned malformed frame with shape %s", arr.shape)
            return None

        channels = arr.shape[2]
        if channels == 4:
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR))
        if channels == 3:
            return np.ascontiguousarray(arr)

        logger.warning("Screen capture returned unsupported channel count %s", channels)
        return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            sct = self._sct
            self._sct = None
        if sct is not None:
            self._safe_close_sct(sct)

    def __enter__(self) -> WindowsScreenFrameSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
