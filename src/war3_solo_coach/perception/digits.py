from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np

TEMPLATE_HEIGHT = 24
TEMPLATE_WIDTH = 16
_INNER_HEIGHT = 22
_INNER_WIDTH = 14
_MAX_GLYPH_COMPONENTS = 10

DIGIT_SYMBOLS: tuple[str, ...] = tuple("0123456789")
ALL_SYMBOLS: tuple[str, ...] = DIGIT_SYMBOLS + ("/",)
_SYMBOL_FILENAMES: dict[str, str] = {
    **{d: f"{d}.png" for d in DIGIT_SYMBOLS},
    "/": "slash.png",
}


def _extract_foreground_mask(image: np.ndarray, v_threshold: int = 150) -> np.ndarray:
    if image.size == 0 or image.ndim < 2 or image.ndim > 3:
        return np.zeros((0, 0), dtype=np.uint8)
    if image.ndim == 2:
        return (image >= v_threshold).astype(np.uint8) * 255

    channels = image.shape[2]
    if channels == 1:
        return (image[:, :, 0] >= v_threshold).astype(np.uint8) * 255
    if channels == 2:
        fg = (image[:, :, 0] >= v_threshold) & (image[:, :, 1] >= 128)
        return fg.astype(np.uint8) * 255
    if channels == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return (hsv[:, :, 2] >= v_threshold).astype(np.uint8) * 255

    # 4-channel BGRA (or >4 channels): mask out alpha < 128 before extracting V
    bgr = image[:, :, :3].copy()
    bgr[image[:, :, 3] < 128] = 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 2] >= v_threshold).astype(np.uint8) * 255


def _normalize_glyph(glyph_mask: np.ndarray) -> np.ndarray:
    """Resize a tight binary glyph mask onto a centered (24, 16) float32 canvas preserving aspect ratio."""
    canvas = np.zeros((TEMPLATE_HEIGHT, TEMPLATE_WIDTH), dtype=np.float32)
    if glyph_mask.size == 0:
        return canvas

    ys, xs = np.nonzero(glyph_mask)
    if ys.size == 0:
        return canvas

    tight = glyph_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gh, gw = tight.shape[:2]
    scale = min(_INNER_WIDTH / gw, _INNER_HEIGHT / gh)
    new_w = max(1, min(_INNER_WIDTH, int(round(gw * scale))))
    new_h = max(1, min(_INNER_HEIGHT, int(round(gh * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(tight.astype(np.float32) / 255.0, (new_w, new_h), interpolation=interp)

    y_off = (TEMPLATE_HEIGHT - new_h) // 2
    x_off = (TEMPLATE_WIDTH - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


class DigitTemplateReader:
    """Fast template-matching reader for WC3 HUD integer and fraction (used/max) fields."""

    def __init__(self, templates: Mapping[str, np.ndarray] | None = None) -> None:
        if templates is None:
            built = self.from_opencv_font()
            self._templates = built._templates
            self._template_valid = built._template_valid
        else:
            validated: dict[str, np.ndarray] = {}
            valid_flags: dict[str, bool] = {}
            expected_shape = (TEMPLATE_HEIGHT, TEMPLATE_WIDTH)
            for symbol, tmpl in templates.items():
                arr = np.asarray(tmpl, dtype=np.float32)
                if arr.shape != expected_shape:
                    raise ValueError(
                        f"Template for {symbol!r} must have shape {expected_shape}, got {arr.shape}"
                    )
                validated[symbol] = arr
                valid_flags[symbol] = float(np.std(arr)) >= 1e-6
            self._templates = validated
            self._template_valid = valid_flags

    @property
    def templates(self) -> Mapping[str, np.ndarray]:
        return MappingProxyType(self._templates)

    @classmethod
    def from_opencv_font(
        cls,
        font_scale: float = 0.65,
        thickness: int = 1,
        font_face: int = cv2.FONT_HERSHEY_SIMPLEX,
    ) -> DigitTemplateReader:
        templates: dict[str, np.ndarray] = {}
        for symbol in ALL_SYMBOLS:
            canvas = np.zeros((64, 64), dtype=np.uint8)
            cv2.putText(
                canvas,
                symbol,
                (12, 48),
                font_face,
                font_scale,
                255,
                thickness,
                cv2.LINE_AA,
            )
            mask = (canvas >= 150).astype(np.uint8) * 255
            templates[symbol] = _normalize_glyph(mask)
        return cls(templates=templates)

    @classmethod
    def from_directory(cls, path: str | Path) -> DigitTemplateReader:
        directory = Path(path)
        if not directory.is_dir():
            raise FileNotFoundError(f"Digit template directory does not exist: {directory}")

        templates: dict[str, np.ndarray] = {}
        for symbol, filename in _SYMBOL_FILENAMES.items():
            file_path = directory / filename
            if not file_path.is_file():
                raise FileNotFoundError(f"Missing digit template file: {file_path}")
            buf = np.frombuffer(file_path.read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"Failed to decode digit template image: {file_path}")
            mask = _extract_foreground_mask(img, v_threshold=128)
            templates[symbol] = _normalize_glyph(mask)
        return cls(templates=templates)

    def _extract_glyphs(self, crop_bgr: np.ndarray) -> list[np.ndarray]:
        mask = _extract_foreground_mask(crop_bgr, v_threshold=150)
        if mask.size == 0:
            return []

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        components: list[tuple[int, int, int, int, int]] = []
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            if area < 4 or h < 5:
                continue
            x = int(stats[label_id, cv2.CC_STAT_LEFT])
            y = int(stats[label_id, cv2.CC_STAT_TOP])
            w = int(stats[label_id, cv2.CC_STAT_WIDTH])
            components.append((x, y, w, h, label_id))
            if len(components) > _MAX_GLYPH_COMPONENTS:
                return []

        components.sort(key=lambda item: (item[0], item[1]))

        glyphs: list[np.ndarray] = []
        for x, y, w, h, label_id in components:
            comp_mask = (labels[y : y + h, x : x + w] == label_id).astype(np.uint8) * 255
            glyphs.append(_normalize_glyph(comp_mask))
        return glyphs

    def _match_glyph(self, glyph: np.ndarray, allowed: tuple[str, ...]) -> tuple[str, float]:
        if glyph.shape != (TEMPLATE_HEIGHT, TEMPLATE_WIDTH) or float(np.std(glyph)) < 1e-6:
            return "", 0.0

        padded = np.pad(glyph, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        best_symbol = ""
        best_score = -1.0
        for symbol in allowed:
            template = self._templates.get(symbol)
            if template is None or not self._template_valid.get(symbol, False):
                continue
            result = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
            score = float(np.max(result))
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_symbol = symbol
        return best_symbol, max(0.0, best_score)

    def read_int(
        self,
        crop_bgr: np.ndarray,
        min_confidence: float = 0.55,
    ) -> tuple[int | None, float]:
        glyphs = self._extract_glyphs(crop_bgr)
        if not glyphs:
            return None, 0.0

        chars: list[str] = []
        scores: list[float] = []
        for glyph in glyphs:
            symbol, score = self._match_glyph(glyph, DIGIT_SYMBOLS)
            if score < min_confidence or not symbol.isdigit():
                return None, score
            chars.append(symbol)
            scores.append(score)

        return int("".join(chars)), float(np.mean(scores))

    def read_fraction(
        self,
        crop_bgr: np.ndarray,
        min_confidence: float = 0.55,
    ) -> tuple[tuple[int, int] | None, float]:
        glyphs = self._extract_glyphs(crop_bgr)
        if len(glyphs) < 3:
            return None, 0.0

        chars: list[str] = []
        scores: list[float] = []
        for glyph in glyphs:
            symbol, score = self._match_glyph(glyph, ALL_SYMBOLS)
            if score < min_confidence:
                return None, score
            chars.append(symbol)
            scores.append(score)

        mean_conf = float(np.mean(scores))
        text = "".join(chars)
        parts = text.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return (int(parts[0]), int(parts[1])), mean_conf
        return None, mean_conf
