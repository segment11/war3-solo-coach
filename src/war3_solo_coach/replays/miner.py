from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from war3_solo_coach.replays.objects import lookup_object
from war3_solo_coach.replays.parser import ParsedAction, ParsedPlayer, ParsedReplay

PLAYABLE_RACES: tuple[str, ...] = ("undead", "night_elf", "orc", "human")

EXPANSION_CODES: frozenset[str] = frozenset({"etol", "htow", "ogre", "unpl", "ugol"})
TRACKED_ACTION_KINDS: frozenset[str] = frozenset({"build", "train", "tech", "upgrade", "item"})

RESPONSE_SLUGS: dict[str, str] = {
    "uzg2": "nerubian_tower",
    "uzg1": "spirit_tower",
    "etrp": "ancient_protector",
    "hgtw": "guard_tower",
    "hatw": "arcane_tower",
    "owtw": "watch_tower",
}

EXPANSION_MIN_DIST = 1800.0
EXPANSION_MIN_TIME_S = 90.0
EXPANSION_FALLBACK_MIN_TIME_S = 120.0
FORWARD_MAX_OPP_DIST = 2400.0
FORWARD_MAX_TIME_S = 240.0

OpponentPosture = Literal["early_pressure", "fast_tech", "fast_expand", "standard"]
MatchResult = Literal["win", "loss", "unknown"]
HeroOpenerType = Literal["altar", "tavern", "unknown"]


class TimingStats(BaseModel):
    count: int
    p25_s: float
    median_s: float
    p75_s: float


class MatchRecord(BaseModel):
    file: str
    map_name: str
    duration_s: float
    target_player: str
    opponent_player: str
    opponent_race: str
    result: MatchResult
    hero_order: list[str]
    hero_opener_type: HeroOpenerType
    opponent_archetype: str
    opponent_posture: OpponentPosture
    first_timings_s: dict[str, float]
    opponent_timings_s: dict[str, float]
    expansion_times_s: list[float]
    opponent_expansion_times_s: list[float]


class MatchupStats(BaseModel):
    target_race: str
    opponent_race: str
    games: int
    wins: int
    losses: int
    unknown_results: int
    opponent_archetypes: dict[str, int] = Field(default_factory=dict)
    opponent_postures: dict[str, int] = Field(default_factory=dict)
    building_timings: dict[str, TimingStats] = Field(default_factory=dict)
    response_timings: dict[str, TimingStats] = Field(default_factory=dict)
    win_timings: dict[str, TimingStats] = Field(default_factory=dict)
    loss_timings: dict[str, TimingStats] = Field(default_factory=dict)
    records: list[MatchRecord] = Field(default_factory=list)


class CorpusSummary(BaseModel):
    target_race: str
    total_replays: int
    analyzed_1v1_games: int
    skipped_replays: int
    matchups: dict[str, MatchupStats] = Field(default_factory=dict)


def _percentile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _compute_timing_stats(values: list[float]) -> TimingStats:
    ordered = sorted(values)
    return TimingStats(
        count=len(ordered),
        p25_s=round(_percentile(ordered, 0.25), 2),
        median_s=round(_percentile(ordered, 0.50), 2),
        p75_s=round(_percentile(ordered, 0.75), 2),
    )


def _finite_coords(action: ParsedAction) -> tuple[float, float] | None:
    if (
        action.x is not None
        and action.y is not None
        and math.isfinite(action.x)
        and math.isfinite(action.y)
    ):
        return (action.x, action.y)
    return None


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _compute_base_centroid(actions: list[ParsedAction]) -> tuple[float, float] | None:
    coords: list[tuple[float, float]] = []
    for act in actions:
        if act.kind != "build":
            continue
        pos = _finite_coords(act)
        if pos is not None:
            coords.append(pos)
            if len(coords) >= 3:
                break
    if not coords:
        return None
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    return (float(statistics.median(xs)), float(statistics.median(ys)))


def _extract_first_timings(actions: list[ParsedAction]) -> dict[str, float]:
    timings: dict[str, float] = {}
    for act in actions:
        if act.object_id is None or act.kind not in TRACKED_ACTION_KINDS:
            continue
        if act.object_id not in timings:
            timings[act.object_id] = round(act.time_ms / 1000.0, 2)
    return timings


def _extract_hero_order(actions: list[ParsedAction]) -> list[str]:
    heroes: list[str] = []
    for act in actions:
        if act.object_id is None:
            continue
        meta = lookup_object(act.object_id)
        if meta is not None and meta.category == "hero" and act.object_id not in heroes:
            heroes.append(act.object_id)
    return heroes


def _classify_hero_opener(hero_order: list[str]) -> HeroOpenerType:
    if not hero_order:
        return "unknown"
    meta = lookup_object(hero_order[0])
    if meta is not None and meta.race == "neutral":
        return "tavern"
    return "altar"


def _detect_expansions(
    actions: list[ParsedAction],
    own_centroid: tuple[float, float] | None,
) -> list[float]:
    expansions: list[tuple[float, tuple[float, float] | None]] = []
    seen_any_build = False

    for act in actions:
        if act.kind != "build":
            continue
        t_s = round(act.time_ms / 1000.0, 2)
        if act.object_id in EXPANSION_CODES:
            is_expo = False
            coords = _finite_coords(act)
            if own_centroid is not None and coords is not None:
                if t_s >= EXPANSION_MIN_TIME_S and _distance(coords, own_centroid) >= EXPANSION_MIN_DIST:
                    is_expo = True
            elif t_s >= EXPANSION_FALLBACK_MIN_TIME_S and seen_any_build:
                is_expo = True

            if is_expo:
                # Deduplicate accidental rapid double-clicks on the same expansion placement
                is_dup = False
                if expansions:
                    prev_t, prev_c = expansions[-1]
                    if t_s - prev_t <= 5.0:
                        if coords is None or prev_c is None or _distance(coords, prev_c) <= 400.0:
                            is_dup = True
                if not is_dup:
                    expansions.append((t_s, coords))
        seen_any_build = True

    return [t for t, _ in expansions]


def _is_forward_action(
    action: ParsedAction,
    own_centroid: tuple[float, float] | None,
    opp_centroid: tuple[float, float] | None,
    max_time_s: float = FORWARD_MAX_TIME_S,
) -> bool:
    if action.time_ms / 1000.0 >= max_time_s:
        return False
    pos = _finite_coords(action)
    if opp_centroid is None or pos is None:
        return False
    d_opp = _distance(pos, opp_centroid)
    if own_centroid is not None:
        d_own = _distance(pos, own_centroid)
        return d_opp < d_own or d_opp <= FORWARD_MAX_OPP_DIST
    return d_opp <= FORWARD_MAX_OPP_DIST


def _count_before(actions: list[ParsedAction], codes: set[str], cutoff_s: float) -> int:
    cutoff_ms = cutoff_s * 1000.0
    return sum(1 for act in actions if act.object_id in codes and act.time_ms < cutoff_ms)


def _count_coordless_distinct_before(
    actions: list[ParsedAction],
    codes: set[str],
    cutoff_s: float,
    dedup_window_s: float = 5.0,
) -> int:
    """Count distinct early actions when coordinates are unavailable (deduping rapid re-clicks)."""
    cutoff_ms = cutoff_s * 1000.0
    last_t_s: float | None = None
    count = 0
    for act in actions:
        if act.object_id not in codes or act.time_ms >= cutoff_ms:
            continue
        if _finite_coords(act) is not None:
            continue
        t_s = act.time_ms / 1000.0
        if last_t_s is not None and (t_s - last_t_s) <= dedup_window_s:
            continue
        last_t_s = t_s
        count += 1
    return count


def _has_forward(
    actions: list[ParsedAction],
    codes: set[str],
    own_centroid: tuple[float, float] | None,
    opp_centroid: tuple[float, float] | None,
    cutoff_s: float = FORWARD_MAX_TIME_S,
) -> bool:
    return any(
        act.object_id in codes
        and _is_forward_action(act, own_centroid, opp_centroid, max_time_s=cutoff_s)
        for act in actions
    )


def _classify_opponent(
    opp_race: str,
    opp_actions: list[ParsedAction],
    opp_timings: dict[str, float],
    opp_heroes: list[str],
    opp_expansions: list[float],
    opp_centroid: tuple[float, float] | None,
    my_centroid: tuple[float, float] | None,
) -> tuple[str, OpponentPosture]:
    first_hero = opp_heroes[0] if opp_heroes else None
    inf = math.inf

    if opp_race == "orc":
        has_forward_owtw = _has_forward(opp_actions, {"owtw"}, opp_centroid, my_centroid, 240.0)
        # Only fall back to tower-count heuristic for coordinate-less owtw actions
        coordless_owtw_rush = _count_coordless_distinct_before(opp_actions, {"owtw"}, 240.0) >= 2
        if has_forward_owtw or coordless_owtw_rush:
            return ("tower_rush", "early_pressure")
        early_hh = opp_timings.get("ohun", inf) < 210.0
        rushed_rax_before_altar = (
            opp_timings.get("obar", inf) < 45.0
            and opp_timings.get("obar", inf) < opp_timings.get("oalt", inf)
        )
        if first_hero == "Ofar" and (early_hh or rushed_rax_before_altar):
            return ("fs_hh_pressure", "early_pressure")
        if (
            opp_timings.get("ostr", inf) < 185.0
            and _count_before(opp_actions, {"ogru", "ohun"}, 180.0) <= 2
        ):
            return ("fast_tech", "fast_tech")
        if first_hero == "Obla":
            return ("bm_standard", "standard")
        return ("standard", "standard")

    if opp_race == "human":
        if _has_forward(opp_actions, {"hwtw", "hgtw", "hatw"}, opp_centroid, my_centroid, 240.0):
            return ("tower_rush", "early_pressure")
        if any(t < 270.0 for t in opp_expansions):
            return ("fast_expo", "fast_expand")
        if opp_timings.get("hkee", inf) < 210.0:
            return ("am_tech", "fast_tech")
        return ("standard", "standard")

    if opp_race == "night_elf":
        if (
            opp_timings.get("esen", inf) < 240.0
            or opp_timings.get("edob", inf) < 160.0
            or _has_forward(opp_actions, {"eaom", "etrp"}, opp_centroid, my_centroid, 240.0)
        ):
            return ("huntress_aow_rush", "early_pressure")
        if any(t < 240.0 for t in opp_expansions):
            return ("fast_expo", "fast_expand")
        if opp_timings.get("etoa", inf) < 210.0:
            return ("fast_tech", "fast_tech")
        if first_hero == "Ekee":
            return ("kotg_pressure", "early_pressure")
        if first_hero == "Edem":
            return ("dh_standard", "standard")
        if first_hero is not None:
            meta = lookup_object(first_hero)
            if meta is not None and meta.race == "neutral":
                return ("tavern_opener", "standard")
        return ("standard", "standard")

    if opp_race == "undead":
        if (
            _count_before(opp_actions, {"ugho"}, 210.0) >= 6
            or opp_timings.get("skul", inf) < 180.0
        ):
            return ("ghoul_push", "early_pressure")
        if opp_timings.get("unp1", inf) < 185.0:
            return ("fast_tech", "fast_tech")
        if "ucry" in opp_timings or "ugrv" in opp_timings or first_hero == "Udea":
            return ("fiend_standard", "standard")
        return ("standard", "standard")

    return ("standard", "standard")


def _aggregate_timings(buckets: dict[str, list[float]]) -> dict[str, TimingStats]:
    non_empty = [(key, vals) for key, vals in buckets.items() if vals]
    return {
        key: _compute_timing_stats(vals)
        for key, vals in sorted(non_empty, key=lambda kv: (statistics.median(kv[1]), kv[0]))
    }


class ReplayCorpusMiner:
    """Race-agnostic 1v1 Warcraft III replay corpus miner and archetype classifier."""

    def __init__(self, target_race: str = "undead") -> None:
        if target_race not in PLAYABLE_RACES:
            raise ValueError(
                f"Unsupported target_race {target_race!r}; expected one of {PLAYABLE_RACES}"
            )
        self.target_race = target_race

    def _select_perspectives(
        self, replay: ParsedReplay
    ) -> list[tuple[ParsedPlayer, ParsedPlayer]]:
        if len(replay.players) != 2:
            return []
        p0, p1 = replay.players[0], replay.players[1]
        p0_match = p0.race == self.target_race
        p1_match = p1.race == self.target_race
        if not p0_match and not p1_match:
            return []
        if p0_match and not p1_match:
            return [(p0, p1)]
        if p1_match and not p0_match:
            return [(p1, p0)]

        # Mirror match (both players have target_race)
        if replay.winner_player_id == p0.player_id:
            return [(p0, p1)]
        if replay.winner_player_id == p1.player_id:
            return [(p1, p0)]
        # Unknown winner in mirror: include both perspectives so no data is lost
        return [(p0, p1), (p1, p0)]

    def _build_record(
        self,
        replay: ParsedReplay,
        me: ParsedPlayer,
        opp: ParsedPlayer,
        actions_by_player: dict[int, list[ParsedAction]],
    ) -> MatchRecord:
        my_actions = actions_by_player.get(me.player_id, [])
        opp_actions = actions_by_player.get(opp.player_id, [])

        my_centroid = _compute_base_centroid(my_actions)
        opp_centroid = _compute_base_centroid(opp_actions)

        first_timings = _extract_first_timings(my_actions)
        opp_timings = _extract_first_timings(opp_actions)

        hero_order = _extract_hero_order(my_actions)
        opp_heroes = _extract_hero_order(opp_actions)
        hero_opener_type = _classify_hero_opener(hero_order)

        expansion_times = _detect_expansions(my_actions, my_centroid)
        opp_expansion_times = _detect_expansions(opp_actions, opp_centroid)

        opp_archetype, opp_posture = _classify_opponent(
            opp_race=opp.race,
            opp_actions=opp_actions,
            opp_timings=opp_timings,
            opp_heroes=opp_heroes,
            opp_expansions=opp_expansion_times,
            opp_centroid=opp_centroid,
            my_centroid=my_centroid,
        )

        if replay.winner_player_id is None:
            result: MatchResult = "unknown"
        elif replay.winner_player_id == me.player_id:
            result = "win"
        elif replay.winner_player_id == opp.player_id:
            result = "loss"
        else:
            result = "unknown"

        return MatchRecord(
            file=replay.file,
            map_name=replay.map_name,
            duration_s=round(replay.duration_ms / 1000.0, 2),
            target_player=me.name,
            opponent_player=opp.name,
            opponent_race=opp.race,
            result=result,
            hero_order=hero_order,
            hero_opener_type=hero_opener_type,
            opponent_archetype=opp_archetype,
            opponent_posture=opp_posture,
            first_timings_s=first_timings,
            opponent_timings_s=opp_timings,
            expansion_times_s=expansion_times,
            opponent_expansion_times_s=opp_expansion_times,
        )

    def analyze(self, replays: Sequence[ParsedReplay]) -> CorpusSummary:
        records_by_opp: dict[str, list[MatchRecord]] = defaultdict(list)
        analyzed_replays = 0
        skipped_replays = 0

        for replay in replays:
            perspectives = self._select_perspectives(replay)
            if not perspectives:
                skipped_replays += 1
                continue

            analyzed_replays += 1
            sorted_actions = sorted(replay.actions, key=lambda a: a.time_ms)
            actions_by_player: dict[int, list[ParsedAction]] = defaultdict(list)
            for act in sorted_actions:
                actions_by_player[act.player_id].append(act)

            for me, opp in perspectives:
                record = self._build_record(replay, me, opp, actions_by_player)
                records_by_opp[opp.race].append(record)

        matchups: dict[str, MatchupStats] = {}
        for opp_race, recs in sorted(records_by_opp.items()):
            wins = sum(1 for r in recs if r.result == "win")
            losses = sum(1 for r in recs if r.result == "loss")
            unknown_results = sum(1 for r in recs if r.result == "unknown")

            arch_counts = Counter(r.opponent_archetype for r in recs)
            posture_counts = Counter(r.opponent_posture for r in recs)

            all_buckets: dict[str, list[float]] = defaultdict(list)
            win_buckets: dict[str, list[float]] = defaultdict(list)
            loss_buckets: dict[str, list[float]] = defaultdict(list)
            resp_buckets: dict[str, list[float]] = defaultdict(list)

            for rec in recs:
                for code, t_s in rec.first_timings_s.items():
                    all_buckets[code].append(t_s)
                    if rec.result == "win":
                        win_buckets[code].append(t_s)
                    elif rec.result == "loss":
                        loss_buckets[code].append(t_s)
                    if rec.opponent_posture == "early_pressure":
                        resp_buckets[code].append(t_s)
                        slug = RESPONSE_SLUGS.get(code)
                        if slug is not None:
                            resp_buckets[slug].append(t_s)

            matchups[opp_race] = MatchupStats(
                target_race=self.target_race,
                opponent_race=opp_race,
                games=len(recs),
                wins=wins,
                losses=losses,
                unknown_results=unknown_results,
                opponent_archetypes=dict(arch_counts.most_common()),
                opponent_postures=dict(posture_counts.most_common()),
                building_timings=_aggregate_timings(all_buckets),
                response_timings=_aggregate_timings(resp_buckets),
                win_timings=_aggregate_timings(win_buckets),
                loss_timings=_aggregate_timings(loss_buckets),
                records=recs,
            )

        return CorpusSummary(
            target_race=self.target_race,
            total_replays=len(replays),
            analyzed_1v1_games=analyzed_replays,
            skipped_replays=skipped_replays,
            matchups=matchups,
        )
