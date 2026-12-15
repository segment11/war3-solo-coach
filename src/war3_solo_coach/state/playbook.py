from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from war3_solo_coach.state.models import GameState, OpponentPosture


class PlaybookCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    trigger_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    window_seconds: float = Field(default=25.0, gt=0.0, allow_inf_nan=False)
    min_food: int | None = Field(default=None, ge=0)
    max_food: int | None = Field(default=None, ge=0)
    postures: list[OpponentPosture] | None = None
    skip_postures: list[OpponentPosture] | None = None
    text_en: str = Field(min_length=1)
    text_zh: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_food_bounds(self) -> PlaybookCheckpoint:
        if self.min_food is not None and self.max_food is not None and self.min_food > self.max_food:
            raise ValueError(
                f"Checkpoint {self.id!r} has min_food ({self.min_food}) > max_food ({self.max_food})"
            )
        return self


class PlaybookPatchOverride(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lumber_rate_per_worker: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    min_lumber_rate_pre_t3: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    strategist_summary_suffix: str | None = None


class RacePlaybook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    race: Literal["undead", "night_elf", "orc", "human"]
    name: str = Field(min_length=1)
    supply_building_en: str = Field(min_length=1)
    supply_building_zh: str = Field(min_length=1)
    lumber_worker_en: str = Field(min_length=1)
    lumber_worker_zh: str = Field(min_length=1)
    lumber_rate_per_worker: float = Field(gt=0.0, allow_inf_nan=False)
    min_lumber_rate_pre_t3: float = Field(ge=0.0, allow_inf_nan=False)
    hold_supply_on_fast_tech_food_max: int | None = Field(default=None, ge=0)
    hold_supply_window_s: tuple[float, float] = (165.0, 340.0)
    strategist_summary: str = Field(min_length=1)
    matchups: dict[str, str] = Field(default_factory=dict)
    checkpoints: list[PlaybookCheckpoint] = Field(default_factory=list)
    patch_overrides: dict[str, PlaybookPatchOverride] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_playbook(self) -> RacePlaybook:
        start_s, end_s = self.hold_supply_window_s
        if not (math.isfinite(start_s) and math.isfinite(end_s)):
            raise ValueError("hold_supply_window_s bounds must be finite numbers")
        if start_s < 0.0 or end_s < start_s:
            raise ValueError(
                f"Invalid hold_supply_window_s {self.hold_supply_window_s!r}: require 0 <= start <= end"
            )
        seen_ids: set[str] = set()
        for cp in self.checkpoints:
            if cp.id in seen_ids:
                raise ValueError(f"Duplicate checkpoint id {cp.id!r} in playbook {self.name!r}")
            seen_ids.add(cp.id)
        return self

    def for_patch(self, patch: str) -> RacePlaybook:
        """Return a copy with patch-specific overrides (e.g. '1.27' vs '2.0+') applied."""
        key = patch.strip()
        override = self.patch_overrides.get(key)
        if override is None:
            return self
        updates: dict[str, object] = {}
        if override.lumber_rate_per_worker is not None:
            updates["lumber_rate_per_worker"] = override.lumber_rate_per_worker
        if override.min_lumber_rate_pre_t3 is not None:
            updates["min_lumber_rate_pre_t3"] = override.min_lumber_rate_pre_t3
        if override.strategist_summary_suffix and override.strategist_summary_suffix.strip():
            updates["strategist_summary"] = (
                f"{self.strategist_summary.strip()}\n\n{override.strategist_summary_suffix.strip()}"
            )
        return self.model_copy(update=updates) if updates else self

    def matchup_hint(self, enemy_race: str | None) -> str:
        if not enemy_race:
            return ""
        normalized = enemy_race.strip().lower()
        if not normalized:
            return ""
        if normalized in self.matchups:
            return self.matchups[normalized]
        for key, hint in self.matchups.items():
            if key.strip().lower() == normalized:
                return hint
        return ""

    def due_checkpoints(self, state: GameState, fired_ids: set[str]) -> list[PlaybookCheckpoint]:
        if not state.in_game:
            return []

        due: list[PlaybookCheckpoint] = []
        elapsed = state.elapsed_seconds
        posture = state.opponent_posture

        for cp in self.checkpoints:
            if cp.id in fired_ids:
                continue
            if elapsed < cp.trigger_seconds or elapsed > (cp.trigger_seconds + cp.window_seconds):
                continue
            if cp.postures is not None and posture not in cp.postures:
                continue
            if cp.skip_postures is not None and posture in cp.skip_postures:
                continue
            if cp.min_food is not None and (state.food_used is None or state.food_used < cp.min_food):
                continue
            if cp.max_food is not None and (state.food_used is None or state.food_used > cp.max_food):
                continue
            due.append(cp)

        return due


def load_playbook(path: str | Path) -> RacePlaybook:
    file_path = Path(path)
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Playbook YAML must be a non-empty mapping: {file_path}")
    return RacePlaybook.model_validate(raw)
