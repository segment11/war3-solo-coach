from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class UpkeepLevel(StrEnum):
    NONE = "none"
    LOW = "low"
    HIGH = "high"
    UNKNOWN = "unknown"


class AlertPriority(IntEnum):
    STRATEGY = 1
    MACRO = 2
    PTT_ANSWER = 3
    CRITICAL = 4


class OpponentPosture(StrEnum):
    UNKNOWN = "unknown"
    FAST_TECH = "fast_tech"
    EARLY_PRESSURE = "early_pressure"
    FAST_EXPAND = "fast_expand"
    STANDARD = "standard"


class ActivityState(StrEnum):
    UNKNOWN = "unknown"
    BASE_MACRO = "base_macro"
    MF_CREEPING = "mf_creeping"
    IN_BATTLE = "in_battle"
    SCOUTING = "scouting"


class CampStatus(StrEnum):
    UNKNOWN = "unknown"
    ALIVE = "alive"
    CLEARED_BY_ME = "cleared_by_me"
    CLEARED_BY_ENEMY = "cleared_by_enemy"


class HeroState(BaseModel):
    slot: int = Field(ge=1, le=3)
    hp_pct: float = Field(ge=0.0, le=1.0)
    mana_pct: float = Field(ge=0.0, le=1.0)
    alive: bool = True


class MinimapEvent(BaseModel):
    kind: Literal["attack_ping", "enemy_blip"]
    quadrant: Literal["own_main", "natural", "center", "enemy_half"]
    x: float | None = None
    y: float | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CreepCampState(BaseModel):
    camp_id: str
    tier: Literal["green", "orange", "red"]
    quadrant: str
    status: CampStatus = CampStatus.ALIVE
    last_seen_s: float = Field(default=0.0, ge=0.0)


class QuickResponseEvent(BaseModel):
    signal_id: Literal["QR_5", "QR_6", "QR_7", "QR_A", "QR_S", "QR_D"]
    key: str
    mode: Literal["idle", "awaiting_answer"]
    semantic_action: str
    question_id: str | None = None
    match_elapsed_s: float = Field(default=0.0, ge=0.0)


class GameState(BaseModel):
    in_game: bool = False
    is_paused: bool = False
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    player_race: str = "night_elf"
    enemy_race: str | None = None
    opponent_posture: OpponentPosture = OpponentPosture.UNKNOWN
    activity: ActivityState = ActivityState.UNKNOWN
    camera_quadrant: str | None = None
    gold: int | None = Field(default=None, ge=0)
    lumber: int | None = Field(default=None, ge=0)
    lumber_rate_per_min: float | None = Field(default=None, ge=0.0)
    food_used: int | None = Field(default=None, ge=0)
    food_max: int | None = Field(default=None, ge=0)
    upkeep: UpkeepLevel = UpkeepLevel.UNKNOWN
    idle_worker: bool = False
    heroes: list[HeroState] = Field(default_factory=list)
    minimap_events: list[MinimapEvent] = Field(default_factory=list)
    camps: dict[str, CreepCampState] = Field(default_factory=dict)
    viewport_enemy_spotted: bool = False
    floating_gold_seconds: float = Field(default=0.0, ge=0.0)
    unspent_food_drops: int = Field(default=0, ge=0)

    @property
    def phase(self) -> Literal["early", "mid", "late"]:
        if self.elapsed_seconds < 240.0:
            return "early"
        if self.elapsed_seconds < 600.0:
            return "mid"
        return "late"

    @property
    def is_night(self) -> bool:
        return int(self.elapsed_seconds // 240) % 2 == 1


class VoiceAlert(BaseModel):
    rule_id: str
    priority: AlertPriority
    text_en: str
    text_zh: str
    created_at: float = Field(ge=0.0)
    cooldown_seconds: float = Field(default=15.0, ge=0.0)
    cacheable: bool = True
    is_question: bool = False
    question_id: str | None = None
    default_assumption: str | None = None

    def text_for(self, lang: str) -> str:
        if lang.lower().startswith("zh"):
            return self.text_zh
        return self.text_en
