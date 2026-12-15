"""Screen and offline replay frame capture adapters, HUD profiles, and map creep profiles."""

from war3_solo_coach.capture.base import (
    FrameSource,
    HUDProfile,
    MapCampDef,
    MapCreepProfile,
    NormalizedROI,
    load_hud_profile,
    load_map_profile,
)
from war3_solo_coach.capture.replay import ImageDirFrameSource, VideoFrameSource
from war3_solo_coach.capture.screen import (
    WindowRect,
    WindowsScreenFrameSource,
    enable_windows_dpi_awareness,
    find_war3_window,
)

__all__ = [
    "FrameSource",
    "HUDProfile",
    "ImageDirFrameSource",
    "MapCampDef",
    "MapCreepProfile",
    "NormalizedROI",
    "VideoFrameSource",
    "WindowRect",
    "WindowsScreenFrameSource",
    "enable_windows_dpi_awareness",
    "find_war3_window",
    "load_hud_profile",
    "load_map_profile",
]
