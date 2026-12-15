from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from war3_solo_coach.state.models import (
    ActivityState,
    AlertPriority,
    GameState,
    OpponentPosture,
    UpkeepLevel,
    VoiceAlert,
)
from war3_solo_coach.state.playbook import RacePlaybook

_BASE_ATTACK_PING_QUADRANTS = frozenset({"own_main", "natural"})
_NEARBY_CREEP_QUADRANTS = frozenset({"own_main", "natural", "center"})


class ReflexEngine:
    """Tier 1 deterministic, posture-aware macro and danger reflex engine."""

    def __init__(self, playbook: RacePlaybook) -> None:
        self.playbook: RacePlaybook = playbook
        self._fired_checkpoints: set[str] = set()
        self._muted_rules_until: dict[str, float] = {}

    @property
    def fired_checkpoints(self) -> frozenset[str]:
        return frozenset(self._fired_checkpoints)

    @property
    def muted_rules_until(self) -> Mapping[str, float]:
        return MappingProxyType(self._muted_rules_until)

    def reset(self) -> None:
        self._fired_checkpoints.clear()
        self._muted_rules_until.clear()

    def mute_rule(self, rule_id: str, until_ts: float) -> None:
        if not math.isfinite(until_ts):
            raise ValueError(f"until_ts must be finite, got {until_ts}")
        self._muted_rules_until[rule_id] = float(until_ts)

    def rebase_clock(self, delta: float) -> None:
        """Shift active mute deadlines by `delta` when the match clock is calibrated."""
        if not math.isfinite(delta):
            raise ValueError(f"delta must be finite, got {delta}")
        if not self._muted_rules_until or delta == 0.0:
            return
        self._muted_rules_until = {
            rule_id: until_ts + float(delta)
            for rule_id, until_ts in self._muted_rules_until.items()
        }

    def _is_muted(self, rule_id: str, now: float) -> bool:
        return now < self._muted_rules_until.get(rule_id, float("-inf"))

    def evaluate(self, state: GameState, now: float) -> list[VoiceAlert]:
        if not math.isfinite(now):
            raise ValueError(f"now must be finite, got {now}")
        if state.player_race.strip().lower() != self.playbook.race:
            raise ValueError(
                f"GameState.player_race ({state.player_race!r}) does not match "
                f"playbook race ({self.playbook.race!r})"
            )
        if not state.in_game or state.is_paused:
            return []

        created_at = max(0.0, float(now))
        alerts: list[VoiceAlert] = []

        def _emit(
            rule_id: str,
            priority: AlertPriority,
            text_en: str,
            text_zh: str,
            cooldown_seconds: float,
        ) -> None:
            if self._is_muted(rule_id, now):
                return
            alerts.append(
                VoiceAlert(
                    rule_id=rule_id,
                    priority=priority,
                    text_en=text_en,
                    text_zh=text_zh,
                    created_at=created_at,
                    cooldown_seconds=cooldown_seconds,
                    cacheable=True,
                )
            )

        # ------------------------------------------------------------------
        # 1. CRITICAL alerts (always evaluated, even during IN_BATTLE)
        # ------------------------------------------------------------------
        under_attack = any(
            (ev.kind == "attack_ping" and ev.quadrant in _BASE_ATTACK_PING_QUADRANTS)
            or (ev.kind == "enemy_blip" and ev.quadrant == "own_main")
            for ev in state.minimap_events
        )
        if under_attack:
            _emit(
                rule_id="base_under_attack",
                priority=AlertPriority.CRITICAL,
                text_en="Base under attack! Defend now!",
                text_zh="主矿遇袭，立刻回防！",
                cooldown_seconds=8.0,
            )

        hero_critical = any(hero.alive and hero.hp_pct < 0.25 for hero in state.heroes)
        if hero_critical:
            _emit(
                rule_id="hero_low_hp",
                priority=AlertPriority.CRITICAL,
                text_en="Hero low HP! Pull back or heal!",
                text_zh="英雄残血！立刻拉扯或交保命！",
                cooldown_seconds=10.0,
            )

        # Battle silence: suppress all non-CRITICAL rules during active fights
        if state.activity == ActivityState.IN_BATTLE:
            alerts.sort(key=lambda alert: alert.priority, reverse=True)
            return alerts

        # ------------------------------------------------------------------
        # 2. Macro & Tactical alerts (only when NOT IN_BATTLE)
        # ------------------------------------------------------------------
        if (
            state.food_used is not None
            and state.food_max is not None
            and 0 < state.food_max < 50
            and (state.food_max - state.food_used) <= 3
        ):
            hold_start, hold_end = self.playbook.hold_supply_window_s
            fast_tech_exempt = (
                self.playbook.hold_supply_on_fast_tech_food_max is not None
                and state.food_max == self.playbook.hold_supply_on_fast_tech_food_max
                and state.opponent_posture == OpponentPosture.FAST_TECH
                and hold_start <= state.elapsed_seconds <= hold_end
            )
            if not fast_tech_exempt:
                _emit(
                    rule_id="supply_guard",
                    priority=AlertPriority.MACRO,
                    text_en=f"Supply tight — build {self.playbook.supply_building_en}",
                    text_zh=f"人口紧张，补{self.playbook.supply_building_zh}",
                    cooldown_seconds=15.0,
                )

        if (
            state.food_used is not None
            and 48 <= state.food_used <= 50
            and state.food_max == 50
            and state.upkeep == UpkeepLevel.NONE
        ):
            _emit(
                rule_id="upkeep_guard",
                priority=AlertPriority.MACRO,
                text_en="At 50 food — bank gold before breaking upkeep",
                text_zh="卡50人口攒钱，攒够关键项再破维护",
                cooldown_seconds=25.0,
            )

        if (
            self.playbook.race == "undead"
            and state.elapsed_seconds >= 420.0
            and state.food_used is not None
            and state.food_used >= 46
            and state.food_max == 50
        ):
            _emit(
                rule_id="destroyer_supply_trap",
                priority=AlertPriority.MACRO,
                text_en="Build 5th Ziggurat before morphing Destroyers",
                text_zh="变毁灭额外占2人口，先补第5座通灵塔",
                cooldown_seconds=30.0,
            )

        if (
            180.0 <= state.elapsed_seconds <= 420.0
            and state.lumber_rate_per_min is not None
            and state.lumber_rate_per_min < self.playbook.min_lumber_rate_pre_t3
        ):
            if state.unspent_food_drops > 0:
                text_en = f"Early losses slowed lumber — add {self.playbook.lumber_worker_en}s before Tier 3"
                text_zh = f"前期掉单位导致采木慢，升三本前补{self.playbook.lumber_worker_zh}"
            else:
                text_en = f"Lumber rate low — add {self.playbook.lumber_worker_en}s before Tier 3"
                text_zh = f"采木偏慢，升三本前补{self.playbook.lumber_worker_zh}"
            _emit(
                rule_id="lumber_shortage",
                priority=AlertPriority.MACRO,
                text_en=text_en,
                text_zh=text_zh,
                cooldown_seconds=30.0,
            )

        if state.floating_gold_seconds >= 12.0:
            _emit(
                rule_id="floating_gold",
                priority=AlertPriority.MACRO,
                text_en="Floating gold — spend on tech, units, or items",
                text_zh="余钱过多，立刻攀科技、出兵或买道具",
                cooldown_seconds=20.0,
            )

        if state.idle_worker:
            if self.playbook.race == "undead":
                idle_en = "Idle Acolyte — check mine or base"
                idle_zh = "有空闲侍僧，检查金矿或基地"
            else:
                idle_en = f"Idle {self.playbook.lumber_worker_en} — send to lumber"
                idle_zh = f"有空闲{self.playbook.lumber_worker_zh}，拉去采木"
            _emit(
                rule_id="idle_worker",
                priority=AlertPriority.MACRO,
                text_en=idle_en,
                text_zh=idle_zh,
                cooldown_seconds=12.0,
            )

        if state.activity == ActivityState.MF_CREEPING:
            low_creep_hero = any(hero.alive and hero.hp_pct < 0.55 for hero in state.heroes)
            nearby_enemy = any(
                ev.kind == "enemy_blip" and ev.quadrant in _NEARBY_CREEP_QUADRANTS
                for ev in state.minimap_events
            )
            if low_creep_hero and nearby_enemy:
                _emit(
                    rule_id="creep_risk",
                    priority=AlertPriority.MACRO,
                    text_en="Creep-jack risk! Pull creeps or back off",
                    text_zh="有被抓练级风险，立刻拉怪或撤退",
                    cooldown_seconds=12.0,
                )

        # ------------------------------------------------------------------
        # 3. Playbook Checkpoints (one-shot per match)
        # ------------------------------------------------------------------
        for cp in self.playbook.due_checkpoints(state, self._fired_checkpoints):
            rule_id = f"checkpoint:{cp.id}"
            if self._is_muted(rule_id, now):
                continue
            self._fired_checkpoints.add(cp.id)
            alerts.append(
                VoiceAlert(
                    rule_id=rule_id,
                    priority=AlertPriority.STRATEGY,
                    text_en=cp.text_en,
                    text_zh=cp.text_zh,
                    created_at=created_at,
                    cooldown_seconds=cp.window_seconds,
                    cacheable=True,
                )
            )

        alerts.sort(key=lambda alert: alert.priority, reverse=True)
        return alerts
