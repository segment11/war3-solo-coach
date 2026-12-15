from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from war3_solo_coach.capture.base import MapCreepProfile
from war3_solo_coach.state.models import MinimapEvent

BaseCorner = Literal["bottom_left", "top_right", "top_left", "bottom_right"]
MinimapQuadrant = Literal["own_main", "natural", "center", "enemy_half"]

_CORNER_COORDS: dict[BaseCorner, tuple[tuple[float, float], tuple[float, float]]] = {
    "bottom_left": ((0.0, 1.0), (1.0, 0.0)),
    "top_right": ((1.0, 0.0), (0.0, 1.0)),
    "top_left": ((0.0, 0.0), (1.0, 1.0)),
    "bottom_right": ((1.0, 1.0), (0.0, 0.0)),
}


class MinimapAnalysis(BaseModel):
    camera_quadrant: MinimapQuadrant | None = None
    camera_pos: tuple[float, float] | None = None
    events: list[MinimapEvent] = Field(default_factory=list)
    camp_dot_visible: dict[str, bool] = Field(default_factory=dict)


class MinimapWatcher:
    """Tracks camera trapezoid, enemy red blips, attack pings, and creep camp dots on the minimap."""

    def __init__(
        self,
        own_base_quadrant: BaseCorner = "bottom_left",
        map_profile: MapCreepProfile | None = None,
    ) -> None:
        if own_base_quadrant not in _CORNER_COORDS:
            raise ValueError(f"Unsupported own_base_quadrant: {own_base_quadrant!r}")
        self.own_base_quadrant: BaseCorner = own_base_quadrant
        self.map_profile = map_profile
        self._prev_v: np.ndarray | None = None
        self._prev_had_camera: bool = False

    def reset(self) -> None:
        self._prev_v = None
        self._prev_had_camera = False

    def set_map_profile(self, map_profile: MapCreepProfile | None) -> None:
        self.map_profile = map_profile

    def quadrant_for(self, nx: float, ny: float) -> MinimapQuadrant:
        own_corner, opp_corner = _CORNER_COORDS[self.own_base_quadrant]
        d_own = math.hypot(nx - own_corner[0], ny - own_corner[1])
        d_opp = math.hypot(nx - opp_corner[0], ny - opp_corner[1])
        if d_own <= 0.35:
            return "own_main"
        if d_own <= 0.55:
            return "natural"
        if d_opp <= 0.45:
            return "enemy_half"
        return "center"

    def analyze(self, minimap_bgr: np.ndarray) -> MinimapAnalysis:
        if minimap_bgr.size == 0 or minimap_bgr.ndim < 3 or minimap_bgr.shape[2] < 3:
            return MinimapAnalysis()

        bgr = minimap_bgr[:, :, :3] if minimap_bgr.shape[2] > 3 else minimap_bgr
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        events: list[MinimapEvent] = []

        # 1. White camera trapezoid detection
        camera_pos: tuple[float, float] | None = None
        camera_quadrant: MinimapQuadrant | None = None
        camera_box_mask = np.zeros((h, w), dtype=np.uint8)
        camera_is_hollow = False

        white_mask = ((sat <= 45) & (val >= 220)).astype(np.uint8) * 255
        num_w, labels_w, stats_w, centroids_w = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
        best_label = 0
        best_area = 0
        for label_id in range(1, num_w):
            area = int(stats_w[label_id, cv2.CC_STAT_AREA])
            if area >= 12 and area > best_area:
                best_area = area
                best_label = label_id

        if best_label > 0:
            cx, cy = float(centroids_w[best_label][0]), float(centroids_w[best_label][1])
            nx = min(1.0, max(0.0, cx / float(w)))
            ny = min(1.0, max(0.0, cy / float(h)))
            camera_pos = (nx, ny)
            camera_quadrant = self.quadrant_for(nx, ny)
            camera_box_mask = (labels_w == best_label).astype(np.uint8) * 255
            bw = max(1, int(stats_w[best_label, cv2.CC_STAT_WIDTH]))
            bh = max(1, int(stats_w[best_label, cv2.CC_STAT_HEIGHT]))
            camera_is_hollow = (best_area / float(bw * bh)) < 0.65

        # 2. Red enemy blip detection (Ally Color Mode)
        red_camps = (
            [camp for camp in self.map_profile.camps if camp.tier == "red"]
            if self.map_profile is not None
            else []
        )
        red_mask = (((hue <= 10) | (hue >= 170)) & (sat >= 150) & (val >= 140)).astype(np.uint8) * 255
        num_r, _, stats_r, centroids_r = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
        for label_id in range(1, num_r):
            area = int(stats_r[label_id, cv2.CC_STAT_AREA])
            if area < 6:
                continue
            cx, cy = float(centroids_r[label_id][0]), float(centroids_r[label_id][1])
            nx = min(1.0, max(0.0, cx / float(w)))
            ny = min(1.0, max(0.0, cy / float(h)))
            if any(
                math.hypot(nx - camp.x, ny - camp.y) <= camp.radius * 1.15
                for camp in red_camps
            ):
                continue
            events.append(
                MinimapEvent(
                    kind="enemy_blip",
                    quadrant=self.quadrant_for(nx, ny),
                    x=nx,
                    y=ny,
                )
            )

        # 3. Under-attack ping detection via temporal brightness spike
        if self._prev_v is not None and self._prev_v.shape == val.shape:
            diff = val.astype(np.int16) - self._prev_v.astype(np.int16)
            ping_mask = ((diff > 110) & (val >= 210)).astype(np.uint8) * 255
            num_p, labels_p, stats_p, centroids_p = cv2.connectedComponentsWithStats(ping_mask, connectivity=8)
            for label_id in range(1, num_p):
                area = int(stats_p[label_id, cv2.CC_STAT_AREA])
                if area < 15:
                    continue
                px = int(stats_p[label_id, cv2.CC_STAT_LEFT])
                py = int(stats_p[label_id, cv2.CC_STAT_TOP])
                pw = int(stats_p[label_id, cv2.CC_STAT_WIDTH])
                ph = int(stats_p[label_id, cv2.CC_STAT_HEIGHT])
                comp_roi = labels_p[py : py + ph, px : px + pw] == label_id
                cam_roi = camera_box_mask[py : py + ph, px : px + pw] > 0
                overlap = int(np.count_nonzero(comp_roi & cam_roi))
                if (overlap / float(area)) >= 0.85 and (camera_is_hollow or self._prev_had_camera):
                    # Spike is solely the moved white camera box, not an attack ping
                    continue
                cx, cy = float(centroids_p[label_id][0]), float(centroids_p[label_id][1])
                nx = min(1.0, max(0.0, cx / float(w)))
                ny = min(1.0, max(0.0, cy / float(h)))
                events.append(
                    MinimapEvent(
                        kind="attack_ping",
                        quadrant=self.quadrant_for(nx, ny),
                        x=nx,
                        y=ny,
                    )
                )

        # 4. Creep camp dot visibility check
        camp_dot_visible: dict[str, bool] = {}
        if self.map_profile is not None:
            min_dim = min(w, h)
            for camp in self.map_profile.camps:
                cx = int(round(camp.x * w))
                cy = int(round(camp.y * h))
                radius = max(3, int(camp.radius * min_dim))

                x1 = max(0, cx - radius)
                x2 = min(w, cx + radius + 1)
                y1 = max(0, cy - radius)
                y2 = min(h, cy + radius + 1)
                if x1 >= x2 or y1 >= y2:
                    camp_dot_visible[camp.camp_id] = False
                    continue

                yy, xx = np.ogrid[y1:y2, x1:x2]
                circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius

                roi_h = hue[y1:y2, x1:x2]
                roi_s = sat[y1:y2, x1:x2]
                roi_v = val[y1:y2, x1:x2]
                vivid = circle & (roi_s >= 120) & (roi_v >= 120)

                if camp.tier == "green":
                    tier_mask = vivid & (roi_h >= 38) & (roi_h <= 85)
                elif camp.tier == "orange":
                    tier_mask = vivid & (roi_h >= 10) & (roi_h <= 26)
                else:  # red
                    tier_mask = vivid & ((roi_h <= 9) | (roi_h >= 170))

                camp_dot_visible[camp.camp_id] = int(np.count_nonzero(tier_mask)) >= 4

        self._prev_v = val.copy()
        self._prev_had_camera = camera_pos is not None

        return MinimapAnalysis(
            camera_quadrant=camera_quadrant,
            camera_pos=camera_pos,
            events=events,
            camp_dot_visible=camp_dot_visible,
        )
