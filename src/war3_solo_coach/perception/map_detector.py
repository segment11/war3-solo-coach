from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml

from war3_solo_coach.capture.base import (
    MapCampDef,
    MapCreepProfile,
    load_hud_profile,
    load_map_profile,
)

logger = logging.getLogger(__name__)

CreepTier = Literal["green", "orange", "red"]
CampQuadrant = Literal["own_main", "natural", "center", "enemy_half"]

_DEFAULT_TIER_RADIUS: dict[CreepTier, float] = {
    "green": 0.045,
    "orange": 0.050,
    "red": 0.055,
}

_PREVIEW_TIER_BGR: dict[CreepTier, tuple[int, int, int]] = {
    "green": (40, 235, 40),
    "orange": (20, 155, 255),
    "red": (30, 30, 245),
}

_MIN_DOT_AREA_PX = 4
_MAX_DOT_AREA_RATIO = 0.015


@dataclass(frozen=True)
class DetectedCreepDot:
    """A single creep camp indicator dot detected on a Warcraft III minimap crop."""

    tier: CreepTier
    x: float
    y: float
    area_ratio: float


def detect_creep_dots(
    minimap_bgr: np.ndarray,
    *,
    min_separation_norm: float = 0.035,
    min_px: int = _MIN_DOT_AREA_PX,
    max_area_ratio: float = _MAX_DOT_AREA_RATIO,
) -> list[DetectedCreepDot]:
    """Detect green, orange, and red creep camp dots on a BGR or BGRA minimap crop."""
    if minimap_bgr.size == 0 or minimap_bgr.ndim != 3 or minimap_bgr.shape[2] < 3:
        return []

    bgr = minimap_bgr[:, :, :3] if minimap_bgr.shape[2] > 3 else minimap_bgr
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return []

    total_px = float(h * w)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Match MinimapWatcher HSV thresholds with non-overlapping orange vs red hue bands.
    vivid = (sat >= 120) & (val >= 120)
    tier_masks: tuple[tuple[CreepTier, np.ndarray], ...] = (
        ("green", (vivid & (hue >= 38) & (hue <= 85)).astype(np.uint8) * 255),
        ("orange", (vivid & (hue >= 10) & (hue <= 26)).astype(np.uint8) * 255),
        ("red", (vivid & ((hue <= 9) | (hue >= 170))).astype(np.uint8) * 255),
    )

    candidates: list[DetectedCreepDot] = []
    min_area = max(1, int(min_px))

    for tier, mask in tier_masks:
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            area_ratio = area / total_px
            if area_ratio > max_area_ratio:
                continue
            cx = float(centroids[label_id][0])
            cy = float(centroids[label_id][1])
            nx = min(1.0, max(0.0, cx / float(w)))
            ny = min(1.0, max(0.0, cy / float(h)))
            candidates.append(
                DetectedCreepDot(
                    tier=tier,
                    x=nx,
                    y=ny,
                    area_ratio=area_ratio,
                )
            )

    if not candidates:
        return []

    # Non-maximum suppression by blob size so fringe pixels cannot double-count a camp.
    candidates.sort(key=lambda d: (-d.area_ratio, d.y, d.x, d.tier))
    kept: list[DetectedCreepDot] = []
    for cand in candidates:
        if any(
            math.hypot(cand.x - existing.x, cand.y - existing.y) < min_separation_norm
            for existing in kept
        ):
            continue
        kept.append(cand)

    kept.sort(key=lambda d: (d.y, d.x, d.tier))
    return kept


def _assign_quadrant(x: float, y: float) -> CampQuadrant:
    if x < 0.35 and y < 0.35:
        return "own_main"
    if x > 0.65 and y > 0.65:
        return "enemy_half"
    if (x + y) < 0.85:
        return "natural"
    return "center"


def build_map_profile_from_minimap(
    minimap_bgr: np.ndarray,
    *,
    map_name: str,
) -> MapCreepProfile:
    """Build a validated MapCreepProfile from creep dots detected on a minimap crop."""
    cleaned_name = map_name.strip()
    if not cleaned_name:
        raise ValueError("map_name must be a non-empty string")

    dots = detect_creep_dots(minimap_bgr)
    if not dots:
        raise ValueError(
            f"No creep camp dots detected on minimap for map {cleaned_name!r}; "
            "verify the HUD profile minimap ROI alignment and screenshot clarity."
        )

    ordered = sorted(dots, key=lambda d: (round(d.y, 3), round(d.x, 3), d.tier))
    counters: dict[tuple[CampQuadrant, CreepTier], int] = defaultdict(int)
    camps: list[MapCampDef] = []

    for dot in ordered:
        rx = min(1.0, max(0.0, round(dot.x, 3)))
        ry = min(1.0, max(0.0, round(dot.y, 3)))
        quadrant = _assign_quadrant(rx, ry)
        counters[(quadrant, dot.tier)] += 1
        idx = counters[(quadrant, dot.tier)]
        camps.append(
            MapCampDef(
                camp_id=f"{quadrant}_{dot.tier}_{idx}",
                tier=dot.tier,
                quadrant=quadrant,
                x=rx,
                y=ry,
                radius=_DEFAULT_TIER_RADIUS[dot.tier],
            )
        )

    return MapCreepProfile(map_name=cleaned_name, camps=camps)


def _render_minimap_preview(
    minimap_bgr: np.ndarray,
    profile: MapCreepProfile,
) -> np.ndarray:
    bgr = minimap_bgr[:, :, :3] if minimap_bgr.shape[2] > 3 else minimap_bgr
    preview = bgr.copy()
    h, w = preview.shape[:2]
    min_dim = min(w, h)

    for idx, camp in enumerate(profile.camps, start=1):
        cx = int(round(camp.x * w))
        cy = int(round(camp.y * h))
        rad = max(5, int(round(camp.radius * min_dim * 0.75)))
        color = _PREVIEW_TIER_BGR[camp.tier]
        cv2.circle(preview, (cx, cy), rad, color, 2, cv2.LINE_AA)
        label = f"{idx}:{camp.tier[0].upper()}"
        text_x = min(max(2, cx + rad + 2), max(2, w - 28))
        text_y = min(max(12, cy + 4), max(12, h - 4))
        cv2.putText(
            preview,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    return preview


def extract_map_profile_from_image(
    image_path: str | Path,
    profile_path: str | Path,
    *,
    map_name: str,
    out_yaml: str | Path,
    preview_path: str | Path | None = None,
) -> MapCreepProfile:
    """Extract a pixel-exact MapCreepProfile YAML from a Warcraft III screenshot."""
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    raw_bytes = img_path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Image file is empty: {img_path}")

    frame = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Failed to decode image file: {img_path}")

    hud_profile = load_hud_profile(profile_path)
    minimap_crop = hud_profile.crop(frame, "minimap")
    profile = build_map_profile_from_minimap(minimap_crop, map_name=map_name)

    out_path = Path(out_yaml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_payload = profile.model_dump(mode="python")
    yaml_text = yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True)
    out_path.write_text(yaml_text, encoding="utf-8")

    # Round-trip reload validation ensures generated YAML strictly matches MapCreepProfile.
    validated = load_map_profile(out_path)

    if preview_path is not None:
        preview_img = _render_minimap_preview(minimap_crop, validated)
        preview_out = Path(preview_path)
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", preview_img)
        if not ok or encoded.size == 0:
            raise ValueError(f"Failed to encode minimap preview PNG: {preview_out}")
        preview_out.write_bytes(encoded.tobytes())

    return validated


def load_map_profiles_from_dir(maps_dir: str | Path) -> list[MapCreepProfile]:
    """Load all valid *.yaml / *.yml map creep profiles from a directory sorted by filename."""
    directory = Path(maps_dir)
    if not directory.is_dir():
        return []

    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
    )
    profiles: list[MapCreepProfile] = []
    for path in files:
        try:
            profiles.append(load_map_profile(path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping invalid map profile %s: %s", path, exc)
    return profiles


class MapDetector:
    """Automatically identifies the current 1v1 map from early-game minimap creep camp dots."""

    def __init__(
        self,
        profiles: Sequence[MapCreepProfile],
        *,
        min_match_score: float = 0.65,
        min_margin: float = 0.10,
        confirm_frames: int = 2,
        max_elapsed_seconds: float = 45.0,
        match_tolerance: float = 0.065,
    ) -> None:
        if not math.isfinite(min_match_score) or not (0.0 <= min_match_score <= 1.0):
            raise ValueError(
                f"min_match_score must be finite and within [0.0, 1.0], got {min_match_score}"
            )
        if not math.isfinite(min_margin) or min_margin < 0.0:
            raise ValueError(f"min_margin must be finite and >= 0.0, got {min_margin}")
        if confirm_frames < 1:
            raise ValueError(f"confirm_frames must be >= 1, got {confirm_frames}")
        if not math.isfinite(match_tolerance) or match_tolerance <= 0.0:
            raise ValueError(f"match_tolerance must be finite and > 0, got {match_tolerance}")
        if not math.isfinite(max_elapsed_seconds) or max_elapsed_seconds < 0.0:
            raise ValueError(
                f"max_elapsed_seconds must be finite and >= 0, got {max_elapsed_seconds}"
            )

        self.profiles: list[MapCreepProfile] = list(profiles)
        self.min_match_score: float = float(min_match_score)
        self.min_margin: float = float(min_margin)
        self.confirm_frames: int = int(confirm_frames)
        self.max_elapsed_seconds: float = float(max_elapsed_seconds)
        self.match_tolerance: float = float(match_tolerance)

        self.detected_profile: MapCreepProfile | None = None
        self.last_score: float = 0.0
        self._candidate_name: str | None = None
        self._candidate_streak: int = 0
        self._observation_count: int = 0

    @property
    def observation_count(self) -> int:
        """Number of active early-game minimap observations processed since last reset."""
        return self._observation_count

    def reset(self) -> None:
        """Clear locked map profile and confirmation streak for the next match."""
        self.detected_profile = None
        self.last_score = 0.0
        self._candidate_name = None
        self._candidate_streak = 0
        self._observation_count = 0

    def score_profile(
        self,
        profile: MapCreepProfile,
        dots: Sequence[DetectedCreepDot],
    ) -> float:
        """Compute tier-aware greedy one-to-one nearest-neighbor F1 score for a map profile."""
        if not profile.camps or not dots:
            return 0.0

        pairs: list[tuple[float, int, int]] = []
        for camp_idx, camp in enumerate(profile.camps):
            tol = max(camp.radius, self.match_tolerance)
            for dot_idx, dot in enumerate(dots):
                if dot.tier != camp.tier:
                    continue
                dist = math.hypot(camp.x - dot.x, camp.y - dot.y)
                if dist <= tol:
                    pairs.append((dist, camp_idx, dot_idx))

        pairs.sort(key=lambda item: (item[0], item[1], item[2]))
        used_camps: set[int] = set()
        used_dots: set[int] = set()
        matched = 0

        for _, camp_idx, dot_idx in pairs:
            if camp_idx in used_camps or dot_idx in used_dots:
                continue
            used_camps.add(camp_idx)
            used_dots.add(dot_idx)
            matched += 1

        return (2.0 * matched) / float(len(profile.camps) + len(dots))

    def observe(
        self,
        minimap_bgr: np.ndarray,
        *,
        elapsed_seconds: float = 0.0,
    ) -> MapCreepProfile | None:
        """Observe a minimap frame and return the locked MapCreepProfile once confirmed."""
        if self.detected_profile is not None:
            return self.detected_profile

        if not self.profiles or elapsed_seconds > self.max_elapsed_seconds:
            return None

        self._observation_count += 1
        dots = detect_creep_dots(minimap_bgr)
        if len(dots) < 3:
            self._candidate_name = None
            self._candidate_streak = 0
            return None

        scored = [
            (self.score_profile(profile, dots), profile)
            for profile in self.profiles
        ]
        scored.sort(key=lambda item: (-item[0], item[1].map_name))

        best_score, best_profile = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin_ok = len(scored) == 1 or (best_score - second_score) >= self.min_margin

        if best_score < self.min_match_score or not margin_ok:
            self._candidate_name = None
            self._candidate_streak = 0
            return None

        if self._candidate_name == best_profile.map_name:
            self._candidate_streak += 1
        else:
            self._candidate_name = best_profile.map_name
            self._candidate_streak = 1

        if self._candidate_streak >= self.confirm_frames:
            self.detected_profile = best_profile
            self.last_score = best_score
            return self.detected_profile

        return None
