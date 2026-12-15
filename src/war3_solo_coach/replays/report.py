from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from war3_solo_coach.replays.miner import (
    RESPONSE_SLUGS,
    CorpusSummary,
    MatchRecord,
    MatchupStats,
    TimingStats,
)
from war3_solo_coach.replays.objects import lookup_object

RACE_TAGS: dict[str, str] = {
    "undead": "UD",
    "orc": "ORC",
    "human": "HU",
    "night_elf": "NE",
}

_MATCHUP_DISPLAY_ORDER: tuple[str, ...] = ("orc", "human", "night_elf", "undead")
_RESPONSE_SLUG_SET: frozenset[str] = frozenset(RESPONSE_SLUGS.values())
_SLUG_TO_CODE: dict[str, str] = {slug: code for code, slug in RESPONSE_SLUGS.items()}

_RACE_PLAYBOOK_META: dict[str, dict[str, str]] = {
    "undead": {
        "name": "Undead Draft Playbook (Replay-Mined)",
        "supply_building_en": "Build Ziggurat",
        "supply_building_zh": "补通灵塔",
        "strategist_summary": (
            "Draft 1v1 Undead playbook derived from replay corpus median timings. "
            "Review timing checkpoints, early-pressure Nerubian/Spirit Tower responses, "
            "and matchup notes before promoting to playbooks/undead.yaml."
        ),
    },
    "night_elf": {
        "name": "Night Elf Draft Playbook (Replay-Mined)",
        "supply_building_en": "Build Moon Well",
        "supply_building_zh": "补月亮井",
        "strategist_summary": (
            "Draft 1v1 Night Elf playbook derived from replay corpus median timings. "
            "Review Altar/Tavern hero openers, Ancient of War timings, expansion windows, "
            "and defensive Ancient Protector responses before promoting."
        ),
    },
    "orc": {
        "name": "Orc Draft Playbook (Replay-Mined)",
        "supply_building_en": "Build Orc Burrow",
        "supply_building_zh": "补地洞",
        "strategist_summary": (
            "Draft 1v1 Orc playbook derived from replay corpus median timings. "
            "Review Altar/Barracks openers, Stronghold tech timings, and Watch Tower "
            "defensive responses before promoting."
        ),
    },
    "human": {
        "name": "Human Draft Playbook (Replay-Mined)",
        "supply_building_en": "Build Farm",
        "supply_building_zh": "补农场",
        "strategist_summary": (
            "Draft 1v1 Human playbook derived from replay corpus median timings. "
            "Review Fast Expo vs Keep tech timings and Guard/Arcane Tower defensive "
            "responses before promoting."
        ),
    },
}

# Curated bilingual checkpoint templates for common race milestones.
# Tuple format: (object_code, checkpoint_id, text_en, text_zh)
_CHECKPOINT_TEMPLATES: dict[str, list[tuple[str, str, str, str]]] = {
    "undead": [
        ("uaod", "opening_altar", "Start Altar of Darkness on schedule", "按时建造黑暗祭坛"),
        ("usep", "opening_crypt", "Drop Crypt for early unit production", "放下地穴开始出兵"),
        ("utom", "opening_shop", "Build Tomb of Relics for Rod timing", "建造遗物墓穴准备买骷髅棒"),
        ("ugrv", "opening_graveyard", "Drop Graveyard for Fiends and lumber", "建造坟场准备出蜘蛛"),
        ("Udea", "first_hero_dk", "Death Knight timing: buy Rod and creep", "DK出炉时间点：买骷髅棒练级"),
        ("uzg2", "defensive_nerubian", "Check Nerubian Tower timing vs early pressure", "检查冰塔时机应对前期压制"),
        ("unp1", "tier2_halls", "Start Halls of the Dead (Tier 2)", "升级亡者大厅（二本）"),
        ("Ulic", "second_hero_lich", "Train Lich at Tier 2 completion", "二本完成训练巫妖"),
        ("uslh", "tier2_slaughterhouse", "Drop Slaughterhouse for Obsidian Statues", "造屠宰场出十胜石雕像"),
        ("unp2", "tier3_citadel", "Start Black Citadel (Tier 3) for Orb/Destroyers", "升级黑色城堡（三本）拿腐球与毁灭"),
    ],
    "night_elf": [
        ("eate", "opening_altar", "Start Altar of Elders on schedule", "按时建造长老祭坛"),
        ("eaom", "opening_aow", "Drop Ancient of War for early creeping", "放下战争古树准备练级"),
        ("eden", "opening_shop", "Build Ancient of Wonders for Dust/Items", "建造奇迹古树准备买道具"),
        ("Edem", "first_hero_dh", "Demon Hunter out: start harass or creeping", "恶魔猎手出炉：骚扰或练级"),
        ("Ekee", "first_hero_kotg", "Keeper of the Grove out: apply early pressure", "丛林守护者出炉：前期压制"),
        ("etrp", "defensive_protector", "Check Ancient Protector timing vs rush", "检查远古守护者防一波"),
        ("etoa", "tier2_toa", "Upgrade to Tree of Ages (Tier 2)", "升级远古之树（二本）"),
        ("eaoe", "tier2_lore", "Drop Ancient of Lore for Dryads/Bears", "造知识古树出小鹿与利爪德鲁伊"),
        ("eaow", "tier2_wind", "Drop Ancient of Wind for Talons/Faeries", "造风之古树出猛禽德鲁伊或精灵龙"),
        ("etoe", "tier3_toe", "Upgrade to Tree of Eternity (Tier 3)", "升级永恒之树（三本）"),
    ],
    "orc": [
        ("oalt", "opening_altar", "Start Altar of Storms on schedule", "按时建造风暴祭坛"),
        ("obar", "opening_barracks", "Drop Barracks for Grunt/Headhunter timing", "造兵营出大G或猎头"),
        ("ovln", "opening_shop", "Build Voodoo Lounge for Salve/Speed Scroll", "建巫毒商店买药膏与加速卷轴"),
        ("Obla", "first_hero_bm", "Blademaster out: scout and harass", "剑圣出炉：侦察并骚扰"),
        ("Ofar", "first_hero_fs", "Far Seer out: pressure with Wolves", "先知出炉：招狼压制"),
        ("owtw", "defensive_watch_tower", "Check Watch Tower timing vs pressure", "检查箭塔时机防压制"),
        ("ostr", "tier2_stronghold", "Upgrade to Stronghold (Tier 2)", "升级要塞（二本）"),
        ("obea", "tier2_beastiary", "Drop Beastiary for Raiders/Kodos", "造兽栏出狼骑与科多"),
        ("osld", "tier2_spirit_lodge", "Drop Spirit Lodge for Spirit Walkers", "造灵魂归宿出白牛"),
        ("ofrt", "tier3_fortress", "Upgrade to Fortress (Tier 3)", "升级堡垒（三本）"),
    ],
    "human": [
        ("halt", "opening_altar", "Start Altar of Kings on schedule", "按时建造国王祭坛"),
        ("hbar", "opening_barracks", "Drop Barracks for Footmen/Riflemen", "造兵营出步兵或火枪"),
        ("hvlt", "opening_vault", "Build Arcane Vault for Regen/Ivory Tower", "造神秘藏宝室买群补与箭塔"),
        ("Hamg", "first_hero_am", "Archmage out: creep or militia fast expo", "大法师出炉：练级或民兵速矿"),
        ("hgtw", "defensive_guard_tower", "Check Guard Tower timing vs pressure", "检查防御塔时机防压制"),
        ("hatw", "defensive_arcane_tower", "Check Arcane Tower timing vs hero harass", "检查圣塔时机防英雄骚扰"),
        ("hkee", "tier2_keep", "Upgrade to Keep (Tier 2)", "升级主城（二本）"),
        ("hars", "tier2_sanctum", "Drop Arcane Sanctum for Priests/Breakers", "造神秘圣地出牧师与破法"),
        ("hcas", "tier3_castle", "Upgrade to Castle (Tier 3)", "升级城堡（三本）"),
    ],
}


def fmt_mmss(seconds: float) -> str:
    """Format seconds as exact mm:ss."""
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _escape_md_cell(text: str) -> str:
    """Escape pipe characters and collapse newlines for safe Markdown table cells."""
    cleaned = " ".join(text.splitlines()).strip()
    return cleaned.replace("|", r"\|")


def _race_tag(race: str) -> str:
    return RACE_TAGS.get(race, race.upper())


def _object_label(code: str) -> str:
    meta = lookup_object(code)
    if meta is not None:
        return f"{_escape_md_cell(meta.name)} (`{_escape_md_cell(code)}`)"
    return f"`{_escape_md_cell(code)}`"


def _response_label(key: str) -> str:
    if key in _RESPONSE_SLUG_SET:
        code = _SLUG_TO_CODE[key]
        meta = lookup_object(code)
        pretty = meta.name if meta is not None else key
        return f"`{_escape_md_cell(key)}` ({_escape_md_cell(pretty)} / `{_escape_md_cell(code)}`)"
    return _object_label(key)


def _format_heroes(hero_order: list[str]) -> str:
    if not hero_order:
        return "-"
    labels: list[str] = []
    for code in hero_order:
        meta = lookup_object(code)
        labels.append(_escape_md_cell(meta.name if meta is not None else code))
    return " -> ".join(labels)


def _format_key_record_timings(rec: MatchRecord, limit: int = 5) -> str:
    preferred_cats = {"building", "tech", "hero", "upgrade"}
    chosen: list[tuple[float, str]] = []
    for code, t_s in sorted(rec.first_timings_s.items(), key=lambda kv: (kv[1], kv[0])):
        meta = lookup_object(code)
        if meta is None or meta.category in preferred_cats:
            chosen.append((t_s, f"{code}@{fmt_mmss(t_s)}"))
        if len(chosen) >= limit:
            break
    if rec.expansion_times_s:
        chosen.append((rec.expansion_times_s[0], f"expo@{fmt_mmss(rec.expansion_times_s[0])}"))
    if not chosen:
        return "-"
    return ", ".join(label for _, label in chosen)


def _ordered_matchups(matchups: dict[str, MatchupStats]) -> list[tuple[str, MatchupStats]]:
    ordered: list[tuple[str, MatchupStats]] = []
    seen: set[str] = set()
    for race in _MATCHUP_DISPLAY_ORDER:
        if race in matchups:
            ordered.append((race, matchups[race]))
            seen.add(race)
    for race in sorted(matchups):
        if race not in seen:
            ordered.append((race, matchups[race]))
    return ordered


def _render_timing_table(stats: MatchupStats) -> list[str]:
    if not stats.building_timings:
        return ["_No tracked object timings recorded._"]
    lines = [
        "| Object | Count | p25 | Median | p75 | Win Median | Loss Median |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = sorted(
        stats.building_timings.items(),
        key=lambda kv: (kv[1].median_s, kv[0]),
    )
    for code, ts in rows:
        win_ts = stats.win_timings.get(code)
        loss_ts = stats.loss_timings.get(code)
        win_str = fmt_mmss(win_ts.median_s) if win_ts is not None else "-"
        loss_str = fmt_mmss(loss_ts.median_s) if loss_ts is not None else "-"
        lines.append(
            f"| {_object_label(code)} | {ts.count} | {fmt_mmss(ts.p25_s)} | "
            f"{fmt_mmss(ts.median_s)} | {fmt_mmss(ts.p75_s)} | {win_str} | {loss_str} |"
        )
    return lines


def _render_response_table(response_timings: dict[str, TimingStats]) -> list[str]:
    # Show readable defense slugs first, then other timings chronologically (avoid duplicate rows for slugged codes)
    slug_items = [
        (k, v) for k, v in response_timings.items() if k in _RESPONSE_SLUG_SET
    ]
    slugged_codes = {_SLUG_TO_CODE[k] for k, _ in slug_items}
    other_items = [
        (k, v)
        for k, v in response_timings.items()
        if k not in _RESPONSE_SLUG_SET and k not in slugged_codes
    ]
    slug_items.sort(key=lambda kv: (kv[1].median_s, kv[0]))
    other_items.sort(key=lambda kv: (kv[1].median_s, kv[0]))

    lines = [
        "| Response / Object | Count | p25 | Median | p75 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, ts in [*slug_items, *other_items]:
        lines.append(
            f"| {_response_label(key)} | {ts.count} | {fmt_mmss(ts.p25_s)} | "
            f"{fmt_mmss(ts.median_s)} | {fmt_mmss(ts.p75_s)} |"
        )
    return lines


def render_markdown_report(summary: CorpusSummary) -> str:
    """Render an evidence-backed Markdown review report from a mined CorpusSummary."""
    target_tag = _race_tag(summary.target_race)
    total_wins = sum(m.wins for m in summary.matchups.values())
    total_losses = sum(m.losses for m in summary.matchups.values())
    total_unknown = sum(m.unknown_results for m in summary.matchups.values())
    total_records = sum(m.games for m in summary.matchups.values())

    lines: list[str] = [
        f"# Warcraft III 1v1 Replay Corpus Report ({target_tag})",
        "",
        "## Corpus Overview",
        "",
        f"- **Target Race:** `{summary.target_race}` ({target_tag})",
        f"- **Total Replays Scanned:** {summary.total_replays}",
        f"- **1v1 Games Analyzed:** {summary.analyzed_1v1_games} ({total_records} player perspectives)",
        f"- **Skipped Replays:** {summary.skipped_replays}",
        f"- **Overall Record:** {total_wins}W - {total_losses}L - {total_unknown}U",
        "",
    ]

    if not summary.matchups:
        lines.append("_No matching 1v1 games were found for the target race._")
        lines.append("")
        return "\n".join(lines)

    for opp_race, stats in _ordered_matchups(summary.matchups):
        opp_tag = _race_tag(opp_race)
        decided = stats.wins + stats.losses
        wr_str = f"{(stats.wins / decided * 100.0):.1f}%" if decided > 0 else "N/A"

        lines.extend(
            [
                f"## {target_tag} vs {opp_tag}",
                "",
                (
                    f"- **Games:** {stats.games} "
                    f"(**Wins:** {stats.wins}, **Losses:** {stats.losses}, "
                    f"**Unknown:** {stats.unknown_results}, **Win Rate (decided):** {wr_str})"
                ),
                "",
                "### Opponent Archetypes & Postures",
                "",
                "| Archetype | Count | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for arch, cnt in stats.opponent_archetypes.items():
            share = cnt / stats.games * 100.0 if stats.games else 0.0
            lines.append(f"| `{arch}` | {cnt} | {share:.0f}% |")

        lines.extend(
            [
                "",
                "| Posture | Count | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for posture, cnt in stats.opponent_postures.items():
            share = cnt / stats.games * 100.0 if stats.games else 0.0
            lines.append(f"| `{posture}` | {cnt} | {share:.0f}% |")

        lines.extend(
            [
                "",
                "### Key Timing Distribution",
                "",
                *_render_timing_table(stats),
                "",
            ]
        )

        if stats.response_timings:
            lines.extend(
                [
                    "### Early-Pressure / Rush Response Timings",
                    "",
                    *_render_response_table(stats.response_timings),
                    "",
                ]
            )

        lines.extend(
            [
                "### Per-Match Evidence",
                "",
                "| File | Map | Duration | Result | Heroes | Opener | Opp Archetype | Opp Posture | Key Timings |",
                "| --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in stats.records:
            fname = _escape_md_cell(Path(rec.file).name)
            mname = _escape_md_cell(rec.map_name) if rec.map_name else "-"
            lines.append(
                f"| `{fname}` | {mname} | {fmt_mmss(rec.duration_s)} | {rec.result} | "
                f"{_format_heroes(rec.hero_order)} | {rec.hero_opener_type} | "
                f"`{_escape_md_cell(rec.opponent_archetype)}` | `{_escape_md_cell(rec.opponent_posture)}` | "
                f"{_escape_md_cell(_format_key_record_timings(rec))} |"
            )
        lines.append("")

    return "\n".join(lines)


def _derive_draft_checkpoints(summary: CorpusSummary) -> list[dict[str, object]]:
    win_samples: dict[str, list[float]] = defaultdict(list)
    all_samples: dict[str, list[float]] = defaultdict(list)

    for stats in summary.matchups.values():
        for rec in stats.records:
            for code, t_s in rec.first_timings_s.items():
                all_samples[code].append(t_s)
                if rec.result == "win":
                    win_samples[code].append(t_s)

    def _median_for(code: str) -> float | None:
        if win_samples.get(code):
            return round(float(statistics.median(win_samples[code])), 1)
        if all_samples.get(code):
            return round(float(statistics.median(all_samples[code])), 1)
        return None

    checkpoints: list[dict[str, object]] = []
    used_codes: set[str] = set()

    for code, cp_id, text_en, text_zh in _CHECKPOINT_TEMPLATES.get(summary.target_race, []):
        med = _median_for(code)
        if med is None:
            continue
        used_codes.add(code)
        checkpoints.append(
            {
                "id": cp_id,
                "trigger_seconds": med,
                "window_seconds": 25.0,
                "text_en": f"{text_en} (corpus median {fmt_mmss(med)})",
                "text_zh": f"{text_zh}（录像中位数 {fmt_mmss(med)}）",
            }
        )

    # Fallback: if the corpus had timings outside curated templates and produced < 3 checkpoints,
    # include the earliest observed building/tech/hero objects so the draft is always useful.
    if len(checkpoints) < 3:
        extra_candidates: list[tuple[float, str]] = []
        for code in all_samples:
            if code in used_codes:
                continue
            meta = lookup_object(code)
            if meta is not None and meta.category in {"building", "tech", "hero", "upgrade"}:
                med = _median_for(code)
                if med is not None:
                    extra_candidates.append((med, code))
        for med, code in sorted(extra_candidates)[: max(0, 5 - len(checkpoints))]:
            meta = lookup_object(code)
            label = meta.name if meta is not None else code
            checkpoints.append(
                {
                    "id": f"timing_{code.lower()}",
                    "trigger_seconds": med,
                    "window_seconds": 25.0,
                    "text_en": f"Check {label} timing (corpus median {fmt_mmss(med)})",
                    "text_zh": f"检查 {label} 时间点（录像中位数 {fmt_mmss(med)}）",
                }
            )

    checkpoints.sort(key=lambda item: float(item["trigger_seconds"]))
    return checkpoints


def _derive_matchup_notes(summary: CorpusSummary) -> dict[str, str]:
    notes: dict[str, str] = {}
    for opp_race, stats in _ordered_matchups(summary.matchups):
        top_archs = ", ".join(
            f"{arch} ({cnt}/{stats.games})"
            for arch, cnt in list(stats.opponent_archetypes.items())[:3]
        )
        parts = [
            f"Sample: {stats.games} games ({stats.wins}W-{stats.losses}L-{stats.unknown_results}U).",
        ]
        if top_archs:
            parts.append(f"Common enemy openings: {top_archs}.")
        slug_responses = [
            f"{slug} @ {fmt_mmss(ts.median_s)}"
            for slug, ts in stats.response_timings.items()
            if slug in _RESPONSE_SLUG_SET
        ]
        if slug_responses:
            parts.append(f"Early-pressure responses: {', '.join(slug_responses)}.")
        notes[opp_race] = " ".join(parts)
    return notes


def export_draft_playbook(summary: CorpusSummary, out_path: str | Path) -> Path:
    """Export a Phase-1-compatible draft YAML playbook derived from replay corpus timings."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    meta = _RACE_PLAYBOOK_META.get(
        summary.target_race,
        {
            "name": f"{summary.target_race.title()} Draft Playbook",
            "supply_building_en": "Build Supply",
            "supply_building_zh": "补人口建筑",
            "strategist_summary": "Draft playbook derived from replay corpus analysis.",
        },
    )

    payload = {
        "race": summary.target_race,
        "name": meta["name"],
        "supply_building_en": meta["supply_building_en"],
        "supply_building_zh": meta["supply_building_zh"],
        "strategist_summary": meta["strategist_summary"],
        "matchups": _derive_matchup_notes(summary),
        "checkpoints": _derive_draft_checkpoints(summary),
    }

    target.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return target
