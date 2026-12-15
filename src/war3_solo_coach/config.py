from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

GamePatch = Literal["1.27", "2.0+"]
QuickResponseSignalId = Literal["QR_5", "QR_6", "QR_7", "QR_A", "QR_S", "QR_D"]
_REQUIRED_QR_SIGNALS: tuple[QuickResponseSignalId, ...] = (
    "QR_5",
    "QR_6",
    "QR_7",
    "QR_A",
    "QR_S",
    "QR_D",
)
_DEFAULT_QR_BINDINGS: dict[QuickResponseSignalId, str] = {
    "QR_5": "5",
    "QR_6": "6",
    "QR_7": "7",
    "QR_A": "a",
    "QR_S": "s",
    "QR_D": "d",
}


class CaptureConfig(BaseModel):
    fps: float = Field(default=2.0, gt=0.1, le=10.0)
    window_title_keywords: list[str] = Field(default_factory=lambda: ["Warcraft III", "War3"])
    jpeg_max_width: int = 768
    jpeg_quality: int = 70


class VLMConfig(BaseModel):
    enabled: bool = True
    provider: Literal["openai_compat", "ollama"] = "openai_compat"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    model: str = "gemini-2.0-flash"
    api_key: str | None = None
    api_key_env: str = "WAR3_SOLO_COACH_API_KEY"
    periodic_interval_seconds: float = 25.0
    min_match_seconds_for_periodic: float = 120.0
    timeout_seconds: float = Field(default=8.0, gt=0.0, allow_inf_nan=False)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        return os.environ.get(self.api_key_env, "")


class SpeechConfig(BaseModel):
    tts_engine: Literal["edge", "pyttsx3", "console"] = "edge"
    voice_en: str = "en-US-AriaNeural"
    voice_zh: str = "zh-CN-XiaoxiaoNeural"
    ttl_seconds: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    cache_dir: str = "cache/voices"
    stt_base_url: str | None = None
    stt_model: str = "whisper-1"
    stt_api_key: str | None = None
    stt_api_key_env: str | None = None
    ptt_hotkey: str = "v"
    scout_hotkey: str = "f8"
    reset_hotkey: str = "f9"
    pause_hotkey: str = "pause"

    def resolve_stt_api_key(self) -> str:
        if self.stt_api_key:
            return self.stt_api_key
        if self.stt_api_key_env:
            return os.environ.get(self.stt_api_key_env, "")
        return ""


class QuickResponseConfig(BaseModel):
    enabled: bool = True
    double_tap_min_ms: float = Field(default=40.0, ge=0.0, allow_inf_nan=False)
    double_tap_max_ms: float = Field(default=260.0, gt=0.0, allow_inf_nan=False)
    micro_spam_settle_ms: float = Field(default=120.0, ge=0.0, allow_inf_nan=False)
    question_window_seconds: float = Field(default=8.0, gt=0.0, allow_inf_nan=False)
    mute_duration_seconds: float = Field(default=90.0, gt=0.0, allow_inf_nan=False)
    per_signal_cooldown_ms: float = Field(default=2000.0, ge=0.0, allow_inf_nan=False)
    ignore_with_modifiers: bool = True
    foreground_only: bool = True
    chat_pause: bool = True
    bindings: dict[QuickResponseSignalId, str] = Field(
        default_factory=lambda: dict(_DEFAULT_QR_BINDINGS)
    )

    @field_validator("bindings")
    @classmethod
    def _validate_bindings(
        cls,
        value: dict[QuickResponseSignalId, str],
    ) -> dict[QuickResponseSignalId, str]:
        missing = [sig for sig in _REQUIRED_QR_SIGNALS if sig not in value]
        if missing:
            raise ValueError(f"Missing required quick_response bindings: {missing}")

        normalized: dict[QuickResponseSignalId, str] = {}
        seen_keys: dict[str, QuickResponseSignalId] = {}
        for sig in _REQUIRED_QR_SIGNALS:
            raw_key = value[sig]
            cleaned = raw_key.strip().lower()
            if not cleaned:
                raise ValueError(f"Binding for {sig} must be a non-empty key")
            if cleaned in seen_keys:
                raise ValueError(
                    f"Duplicate quick_response key binding {cleaned!r} for {seen_keys[cleaned]} and {sig}"
                )
            seen_keys[cleaned] = sig
            normalized[sig] = cleaned
        return normalized

    @model_validator(mode="after")
    def _validate_timing_bounds(self) -> QuickResponseConfig:
        if self.double_tap_min_ms >= self.double_tap_max_ms:
            raise ValueError(
                f"double_tap_min_ms ({self.double_tap_min_ms}) must be < "
                f"double_tap_max_ms ({self.double_tap_max_ms})"
            )
        return self


class ExternalReferenceConfig(BaseModel):
    path: str = Field(min_length=1)
    include_sections: list[str] = Field(default_factory=list)
    exclude_sections: list[str] = Field(default_factory=list)
    max_chars: int = Field(default=4000, gt=0)
    matchup_aware: bool = True

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("External reference path must be non-empty")
        return cleaned


class AppConfig(BaseModel):
    language: Literal["en", "zh"] = "en"
    patch: GamePatch = "1.27"
    race: str = "undead"
    profile: str = "profiles/classic_16x9.yaml"
    playbook_dir: str = "playbooks"
    log_dir: str = "logs"
    db_path: str = "data/coach.db"
    knowledge_path: str = "knowledge/war3-solo-coach.md"
    external_references: list[ExternalReferenceConfig] = Field(default_factory=list)
    maps_dir: str = "maps"
    map_profile: str | None = None
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    quick_response: QuickResponseConfig = Field(default_factory=QuickResponseConfig)


def resolve_resource_path(
    path: str | Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Resolve a bundled or workspace resource path (CWD -> base_dir -> PyInstaller _MEIPASS)."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return candidate

    expanded_base = Path(base_dir).expanduser() if base_dir is not None else None
    if expanded_base is not None:
        from_base = expanded_base / candidate
        if from_base.exists():
            return from_base

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        from_bundle = Path(meipass) / candidate
        if from_bundle.exists():
            return from_bundle

    if expanded_base is not None:
        return expanded_base / candidate
    return candidate


def load_config(path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}
    return AppConfig.model_validate(raw)
