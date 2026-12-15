from __future__ import annotations

import logging
import os
from pathlib import Path

from pydantic import ValidationError
import pytest

from war3_solo_coach.app import CoachApp
from war3_solo_coach.brain import StrategistClient
from war3_solo_coach.config import (
    AppConfig,
    ExternalReferenceConfig,
    VLMConfig,
    load_config,
    resolve_resource_path,
)
from war3_solo_coach.state import (
    ExternalReferenceLoader,
    GameState,
    load_knowledge,
    load_playbook,
    parse_external_markdown,
)
from war3_solo_coach.voice.tts import ConsoleTTSBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_HEADER = (
    "# Supplemental External References "
    "(Read-Only; Live Coach & Net-Cost Rules Above Take Precedence)"
)


def test_section_filtering_parent_child_dedup_review_meta_and_code_fences(tmp_path: Path) -> None:
    md_path = tmp_path / "tactics.md"
    md_path.write_text(
        "\ufeff# Title\n"
        "\n"
        "## [meta] Internal Editing Guide\n"
        "Never include this meta body.\n"
        "### Meta Subnote\n"
        "Never include this meta child.\n"
        "\n"
        "## [review] Evidence Table\n"
        "Never include review evidence.\n"
        "### Review Child Win\n"
        "Never include review child.\n"
        "\n"
        "## 0. 通用骨架\n"
        "### 0.1 开局骨架\n"
        "AoW creeps first camp.\n"
        "```markdown\n"
        "## Fake Heading Inside Backtick Fence\n"
        "### Fake Subheading Inside Backtick Fence\n"
        "```\n"
        "Keep text after backtick fence.\n"
        "~~~\n"
        "## Fake Heading Inside Tilde Fence\n"
        "~~~\n"
        "### 0.2 英雄选择\n"
        "DH or KOTG opener.\n"
        "\n"
        "## 5.1 基准胜率\n"
        "Winrate table we do not want.\n"
        "### 5.2 被 TR 怎么打\n"
        "Pull wisps and keep Moon Wells full.\n"
        "### 5.3 待验证技巧\n"
        "Unverified rumor to exclude.\n",
        encoding="utf-8",
    )

    sections = parse_external_markdown(md_path.read_text(encoding="utf-8-sig"))
    titles = [s.title for s in sections]
    assert "Internal Editing Guide" not in titles
    assert "Meta Subnote" not in titles
    assert "Evidence Table" not in titles
    assert "Review Child Win" not in titles
    assert "Fake Heading Inside Backtick Fence" not in titles
    assert "Fake Subheading Inside Backtick Fence" not in titles
    assert "Fake Heading Inside Tilde Fence" not in titles

    # Include parent ## ("通用骨架") AND one of its children ("开局骨架") to verify no duplication,
    # plus a standalone ### ("被 TR 怎么打") whose parent ## ("基准胜率") is not included.
    ref = ExternalReferenceConfig(
        path=str(md_path),
        include_sections=["通用骨架", "开局骨架", "被 TR 怎么打", "Review Child Win", "Internal Editing Guide"],
        exclude_sections=["待验证", "英雄选择"],
        max_chars=4000,
        matchup_aware=False,
    )
    loader = ExternalReferenceLoader([ref])
    rendered = loader.render_for_match()

    assert rendered.startswith(EXPECTED_HEADER)
    assert "## 0. 通用骨架" in rendered
    assert rendered.count("### 0.1 开局骨架") == 1
    assert "AoW creeps first camp." in rendered
    assert "## Fake Heading Inside Backtick Fence" in rendered
    assert "Keep text after backtick fence." in rendered
    assert "### 5.2 被 TR 怎么打" in rendered
    assert "Pull wisps and keep Moon Wells full." in rendered

    # Excluded parent/children & [review]/[meta] must never appear
    assert "0.2 英雄选择" not in rendered
    assert "基准胜率" not in rendered
    assert "待验证技巧" not in rendered
    assert "Internal Editing Guide" not in rendered
    assert "Meta Subnote" not in rendered
    assert "Evidence Table" not in rendered
    assert "Review Child Win" not in rendered


def test_empty_include_sections_loads_all_non_review_meta_and_respects_exclude(tmp_path: Path) -> None:
    md_path = tmp_path / "knowledge.md"
    md_path.write_text(
        "## [meta] Meta\nSkip meta.\n"
        "## [prompt] 暗夜门槛速查\nKeep threshold.\n"
        "## [prompt] 暗夜可复用规则\nKeep rule.\n"
        "### Excluded Child\nDrop child.\n"
        "## [review] 审阅记录\nSkip review.\n",
        encoding="utf-8",
    )

    loader = ExternalReferenceLoader(
        [
            ExternalReferenceConfig(
                path=str(md_path),
                include_sections=[],
                exclude_sections=["excluded child"],
            )
        ]
    )
    rendered = loader.render_for_match()
    assert "## 暗夜门槛速查" in rendered
    assert "Keep threshold." in rendered
    assert "## 暗夜可复用规则" in rendered
    assert "Keep rule." in rendered
    assert "Excluded Child" not in rendered
    assert "Skip meta." not in rendered
    assert "Skip review." not in rendered


def test_matchup_aware_pruning(tmp_path: Path) -> None:
    md_path = tmp_path / "matchups.md"
    md_path.write_text(
        "## 0. 通用骨架\nGeneral opener.\n"
        "## 1. 对人族（NE vs HU）\nHU intro.\n"
        "### 1.1 KOTG Bears\nKOTG vs HU details.\n"
        "## 2. 对兽族（NE vs ORC）\nORC intro.\n"
        "### 2.1 DH Dryad Bear\nBurn BM mana.\n"
        "## 3. 对不死（NE vs UD）\nUD intro.\n"
        "### 3.1 Orb Focus\nFocus Fiends.\n"
        "## 4. 内战（NE vs NE）\nMirror intro.\n"
        "### 4.1 Mirror Bears\nCheck tavern.\n"
        "## 5. Extra Notes\n"
        "### NvO Tip\nExtra vs Orc note.\n"
        "### vs Human Tip\nExtra vs Human note.\n"
        "### NvU Tip\nExtra vs Undead note.\n"
        "### Mirror Tip\nExtra vs NE mirror note.\n",
        encoding="utf-8",
    )

    loader = ExternalReferenceLoader(
        [ExternalReferenceConfig(path=str(md_path), matchup_aware=True, max_chars=8000)]
    )

    orc_rendered = loader.render_for_match("orc", player_race="night_elf")
    assert "General opener." in orc_rendered
    assert "ORC intro." in orc_rendered
    assert "Burn BM mana." in orc_rendered
    assert "Extra vs Orc note." in orc_rendered
    assert "HU intro." not in orc_rendered
    assert "KOTG vs HU details." not in orc_rendered
    assert "UD intro." not in orc_rendered
    assert "Mirror intro." not in orc_rendered
    assert "Extra vs Human note." not in orc_rendered
    assert "Extra vs Undead note." not in orc_rendered
    assert "Extra vs NE mirror note." not in orc_rendered

    hu_rendered = loader.render_for_match("human", player_race="night_elf")
    assert "General opener." in hu_rendered
    assert "HU intro." in hu_rendered
    assert "KOTG vs HU details." in hu_rendered
    assert "Extra vs Human note." in hu_rendered
    assert "ORC intro." not in hu_rendered
    assert "UD intro." not in hu_rendered
    assert "Mirror intro." not in hu_rendered
    assert "Extra vs NE mirror note." not in hu_rendered

    ud_rendered = loader.render_for_match("undead", player_race="night_elf")
    assert "UD intro." in ud_rendered
    assert "Extra vs Undead note." in ud_rendered
    assert "ORC intro." not in ud_rendered
    assert "Extra vs NE mirror note." not in ud_rendered

    ne_rendered = loader.render_for_match("night_elf", player_race="night_elf")
    assert "Mirror intro." in ne_rendered
    assert "Extra vs NE mirror note." in ne_rendered
    assert "ORC intro." not in ne_rendered

    unknown_rendered = loader.render_for_match(None, player_race="night_elf")
    assert "General opener." in unknown_rendered
    assert "HU intro." in unknown_rendered
    assert "ORC intro." in unknown_rendered
    assert "UD intro." in unknown_rendered
    assert "Mirror intro." in unknown_rendered

    # matchup_aware=False keeps everything even when enemy_race is known
    unpruned_loader = ExternalReferenceLoader(
        [ExternalReferenceConfig(path=str(md_path), matchup_aware=False, max_chars=8000)]
    )
    unpruned = unpruned_loader.render_for_match("orc", player_race="night_elf")
    assert "HU intro." in unpruned
    assert "ORC intro." in unpruned
    assert "UD intro." in unpruned
    assert "Mirror intro." in unpruned


def test_matchup_pruning_false_positives_multi_race_parent_night_elf_zh_and_undead_mirror(
    tmp_path: Path,
) -> None:
    md_path = tmp_path / "edge_matchups.md"
    md_path.write_text(
        "## Unit & Spell Reference\n"
        "### Huntress Timing\nHuntress body.\n"
        "### Necromancer Push\nNecromancer body.\n"
        "### Dragonhawk Cloud\nCloud body.\n"
        "### Force of Nature\nForce body.\n"
        "### Blademaster Mirror Image\nMirror Image body.\n"
        "### Mirror Images Scouting\nMirror Images body.\n"
        "## 对暗夜通用\nVs NE zh body.\n"
        "## 内战\nGeneric mirror body.\n"
        "## 4. 内战（NE vs NE）\nExplicit NE mirror body.\n"
        "## 对人族 / 对兽族\n"
        "### vs HU\nOnly HU child body.\n"
        "### vs ORC\nOnly ORC child body.\n"
        "## 对人族\n"
        "### vs ORC cross-check\nCross-race child body.\n",
        encoding="utf-8",
    )

    loader = ExternalReferenceLoader(
        [ExternalReferenceConfig(path=str(md_path), matchup_aware=True, max_chars=8000)]
    )

    # 1. Undead player vs Undead: keeps generic 内战, drops explicit NE mirror and 对暗夜, keeps all false-positive titles
    ud_vs_ud = loader.render_for_match("undead", player_race="undead")
    for expected in (
        "Huntress body.",
        "Necromancer body.",
        "Cloud body.",
        "Force body.",
        "Mirror Image body.",
        "Mirror Images body.",
        "Generic mirror body.",
    ):
        assert expected in ud_vs_ud
    assert "Vs NE zh body." not in ud_vs_ud
    assert "Explicit NE mirror body." not in ud_vs_ud
    assert "Only HU child body." not in ud_vs_ud
    assert "Only ORC child body." not in ud_vs_ud
    assert "Cross-race child body." not in ud_vs_ud

    # 2. Undead player vs Night Elf: keeps 对暗夜 & explicit NE mirror, prunes generic 内战
    ud_vs_ne = loader.render_for_match("night_elf", player_race="undead")
    assert "Vs NE zh body." in ud_vs_ne
    assert "Explicit NE mirror body." in ud_vs_ne
    assert "Generic mirror body." not in ud_vs_ne
    assert "Mirror Image body." in ud_vs_ne

    # 3. Multi-race parent + single-race child checked independently (no leakage!)
    ne_vs_orc = loader.render_for_match("orc", player_race="night_elf")
    assert "Only ORC child body." in ne_vs_orc
    assert "Only HU child body." not in ne_vs_orc
    assert "Cross-race child body." not in ne_vs_orc
    assert "Vs NE zh body." not in ne_vs_orc
    assert "Generic mirror body." not in ne_vs_orc

    ne_vs_hu = loader.render_for_match("human", player_race="night_elf")
    assert "Only HU child body." in ne_vs_hu
    assert "Only ORC child body." not in ne_vs_hu
    assert "Cross-race child body." not in ne_vs_hu

    # 4. Standalone caller (player_race=None): bare generic 内战 is conservatively kept,
    #    while explicit NE mirror is still pruned vs Orc.
    standalone_orc = loader.render_for_match("orc")
    assert "Generic mirror body." in standalone_orc
    assert "Explicit NE mirror body." not in standalone_orc
    assert "Vs NE zh body." not in standalone_orc

    # 5. StrategistClient with Undead playbook automatically passes player_race="undead"
    ud_playbook = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml").for_patch("1.27")
    ud_client = StrategistClient(
        VLMConfig(),
        ud_playbook,
        language="zh",
        patch="1.27",
        external_refs=loader,
    )
    ud_mirror_prompt = ud_client.build_messages(
        GameState(in_game=True, elapsed_seconds=120.0, player_race="undead", enemy_race="undead")
    )[0]["content"]
    assert "Generic mirror body." in ud_mirror_prompt
    assert "Explicit NE mirror body." not in ud_mirror_prompt

    ud_vs_ne_prompt = ud_client.build_messages(
        GameState(in_game=True, elapsed_seconds=120.0, player_race="undead", enemy_race="night_elf")
    )[0]["content"]
    assert "Vs NE zh body." in ud_vs_ne_prompt
    assert "Generic mirror body." not in ud_vs_ne_prompt


def test_parse_external_markdown_strips_direct_utf8_bom() -> None:
    sections = parse_external_markdown("\ufeff## Heading\nBody line.\n")
    assert len(sections) == 1
    assert sections[0].level == 2
    assert sections[0].title == "Heading"
    assert sections[0].body == "Body line."


def test_external_reference_config_negative_validation() -> None:
    with pytest.raises(ValidationError):
        ExternalReferenceConfig(path="")
    with pytest.raises(ValidationError):
        ExternalReferenceConfig(path="   \t\n  ")
    with pytest.raises(ValidationError):
        ExternalReferenceConfig(path="notes.md", max_chars=0)
    with pytest.raises(ValidationError):
        ExternalReferenceConfig(path="notes.md", max_chars=-5)

    trimmed = ExternalReferenceConfig(path="  notes.md  ")
    assert trimmed.path == "notes.md"


def test_directory_path_logs_single_warning_and_skips_cleanly(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dir_target = tmp_path / "not_a_file"
    dir_target.mkdir()
    loader = ExternalReferenceLoader([ExternalReferenceConfig(path=str(dir_target))])

    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.state.knowledge"):
        assert loader.render_for_match() == ""
        assert loader.render_for_match() == ""
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "not a regular file" in warnings[0].message


def test_mtime_and_size_hot_reload_and_zero_io_on_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    md_path = tmp_path / "live_ref.md"
    md_path.write_text("## 0. Opener\nVersion ONE.\n", encoding="utf-8")

    read_calls = 0
    orig_read_text = Path.read_text

    def _counting_read_text(self: Path, *args: object, **kwargs: object) -> str:
        nonlocal read_calls
        if self == md_path:
            read_calls += 1
        return orig_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", _counting_read_text)

    loader = ExternalReferenceLoader([ExternalReferenceConfig(path=str(md_path))])

    first = loader.render_for_match()
    assert "Version ONE." in first
    assert read_calls == 1

    # Unchanged file: zero file reads
    second = loader.render_for_match()
    assert second == first
    assert read_calls == 1

    # Modify file and keep exact same coarse mtime_ns, changing only size -> must reload
    orig_stat = md_path.stat()
    md_path.write_text("## 0. Opener\nVersion TWO with extra bytes.\n", encoding="utf-8")
    os.utime(md_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert md_path.stat().st_mtime_ns == orig_stat.st_mtime_ns
    assert md_path.stat().st_size != orig_stat.st_size

    third = loader.render_for_match()
    assert "Version TWO with extra bytes." in third
    assert "Version ONE." not in third
    assert read_calls == 2

    # Modify file keeping exact same size, advancing mtime_ns -> must reload
    same_size_text = "## 0. Opener\nVersion SIX with extra bytes.\n"
    assert len(same_size_text.encode("utf-8")) == md_path.stat().st_size
    md_path.write_text(same_size_text, encoding="utf-8")
    os.utime(md_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 5_000_000))

    fourth = loader.render_for_match()
    assert "Version SIX with extra bytes." in fourth
    assert read_calls == 3


def test_max_chars_clean_truncation(tmp_path: Path) -> None:
    md_path = tmp_path / "long.md"
    lines = [f"- Tactical bullet line number {i:02d}" for i in range(40)]
    md_path.write_text("## Long Section\n" + "\n".join(lines) + "\n", encoding="utf-8")

    loader = ExternalReferenceLoader(
        [ExternalReferenceConfig(path=str(md_path), max_chars=120)]
    )
    rendered = loader.render_for_match()
    assert rendered.startswith(EXPECTED_HEADER)
    body = rendered[len(EXPECTED_HEADER) + 2 :]
    assert len(body) <= 120
    assert body.endswith("\n... [truncated]")
    # Clean newline boundary: the line before truncation marker should be complete
    pre_marker = body[: -len("\n... [truncated]")]
    last_line = pre_marker.splitlines()[-1]
    assert last_line.startswith("- Tactical bullet line number ")
    assert len(last_line) == len("- Tactical bullet line number 00")

    # Also test tiny max_chars <= len("\n... [truncated]")
    tiny_loader = ExternalReferenceLoader(
        [ExternalReferenceConfig(path=str(md_path), max_chars=10)]
    )
    tiny_rendered = tiny_loader.render_for_match()
    tiny_body = tiny_rendered[len(EXPECTED_HEADER) + 2 :]
    assert len(tiny_body) <= 10


def test_missing_deleted_unreadable_and_recovered_file_graceful_handling(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    md_path = tmp_path / "flaky.md"
    loader = ExternalReferenceLoader([ExternalReferenceConfig(path=str(md_path))])

    with caplog.at_level(logging.WARNING, logger="war3_solo_coach.state.knowledge"):
        # Missing initially -> warns once, returns empty
        assert loader.render_for_match() == ""
        assert loader.render_for_match() == ""
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

        # Create file -> recovers automatically
        md_path.write_text("## Live Tip\nScout at 2:10.\n", encoding="utf-8")
        recovered = loader.render_for_match()
        assert "Scout at 2:10." in recovered

        # Delete file -> clears stale cache, warns once again, does not crash
        md_path.unlink()
        assert loader.render_for_match() == ""
        assert loader.render_for_match() == ""
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2

        # Write invalid UTF-8 bytes -> catches UnicodeError gracefully, warns once (still deduplicated!)
        md_path.write_bytes(b"\xff\xfe\xfa\xfb")
        assert loader.render_for_match() == ""
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2

        # Recover again with valid UTF-8
        md_path.write_text("## Live Tip\nExpand at 5:00.\n", encoding="utf-8")
        assert "Expand at 5:00." in loader.render_for_match()


def test_tilde_expansion_and_relative_base_dir_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    tilde_file = fake_home / "refs" / "notes.md"
    tilde_file.parent.mkdir(parents=True)
    tilde_file.write_text("## Home Ref\nFrom tilde path.\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    resolved_tilde = resolve_resource_path("~/refs/notes.md")
    assert resolved_tilde == tilde_file

    workspace = tmp_path / "workspace"
    sibling = tmp_path / "sibling_repo" / "reference"
    workspace.mkdir()
    sibling.mkdir(parents=True)
    rel_file = sibling / "tactics.md"
    rel_file.write_text("## Sibling Ref\nFrom relative sibling.\n", encoding="utf-8")

    loader = ExternalReferenceLoader(
        [
            ExternalReferenceConfig(path="~/refs/notes.md"),
            ExternalReferenceConfig(path="../sibling_repo/reference/tactics.md"),
        ],
        base_dir=workspace,
    )
    rendered = loader.render_for_match()
    assert "From tilde path." in rendered
    assert "From relative sibling." in rendered


def test_config_loads_external_references_and_example_defaults_empty(tmp_path: Path) -> None:
    example_cfg = load_config(REPO_ROOT / "config.example.yaml")
    assert example_cfg.external_references == []

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
external_references:
  - path: ../war3-replays-coach/reference/tactics.md
    include_sections: ["通用骨架", "对兽族"]
    exclude_sections: ["待验证"]
    max_chars: 3000
    matchup_aware: true
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert len(cfg.external_references) == 1
    ref = cfg.external_references[0]
    assert ref.path == "../war3-replays-coach/reference/tactics.md"
    assert ref.include_sections == ["通用骨架", "对兽族"]
    assert ref.exclude_sections == ["待验证"]
    assert ref.max_chars == 3000
    assert ref.matchup_aware is True


def test_strategist_and_coach_app_integration_with_live_hot_reload(tmp_path: Path) -> None:
    ref_file = tmp_path / "ext_tactics.md"
    ref_file.write_text(
        "## 0. General\nInitial general rule.\n"
        "## 1. 对人族（NE vs HU）\nHU counter rule.\n"
        "## 2. 对兽族（NE vs ORC）\nORC counter rule v1.\n",
        encoding="utf-8",
    )

    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml").for_patch("1.27")
    knowledge = load_knowledge(REPO_ROOT / "knowledge" / "war3-solo-coach.md")

    # 1. Direct StrategistClient.build_messages() verification
    loader = ExternalReferenceLoader([ExternalReferenceConfig(path=str(ref_file))])
    client = StrategistClient(
        VLMConfig(),
        playbook,
        language="zh",
        patch="1.27",
        knowledge=knowledge,
        external_refs=loader,
    )
    state_orc = GameState(in_game=True, elapsed_seconds=180.0, player_race="night_elf", enemy_race="orc")
    messages = client.build_messages(state_orc)
    sys_prompt = messages[0]["content"]
    assert EXPECTED_HEADER in sys_prompt
    assert "Initial general rule." in sys_prompt
    assert "ORC counter rule v1." in sys_prompt
    assert "HU counter rule." not in sys_prompt
    # Precedence: Domain Knowledge & Playbook must come before Supplemental External References
    assert sys_prompt.index("# Domain Knowledge") < sys_prompt.index(EXPECTED_HEADER)
    assert sys_prompt.index("# Active Playbook:") < sys_prompt.index(EXPECTED_HEADER)

    # 2. CoachApp auto-wiring from AppConfig.external_references + hot reload on disk edit
    app_cfg = AppConfig(
        language="zh",
        patch="1.27",
        race="night_elf",
        db_path=":memory:",
        external_references=[
            ExternalReferenceConfig(
                path=str(ref_file),
                matchup_aware=True,
                max_chars=4000,
            )
        ],
    )
    app = CoachApp(
        app_cfg,
        base_dir=REPO_ROOT,
        tts=ConsoleTTSBackend(),
        enable_vlm=True,
    )
    try:
        assert app.external_refs is not None
        assert app.strategist is not None
        assert app.strategist.external_refs is app.external_refs

        prompt_before = app.strategist.build_messages(state_orc)[0]["content"]
        assert "ORC counter rule v1." in prompt_before

        # Edit external file on disk -> next build_messages() reflects update without recreating CoachApp
        orig_stat = ref_file.stat()
        ref_file.write_text(
            "## 0. General\nInitial general rule.\n"
            "## 1. 对人族（NE vs HU）\nHU counter rule.\n"
            "## 2. 对兽族（NE vs ORC）\nORC counter rule v2 HOT RELOADED.\n",
            encoding="utf-8",
        )
        os.utime(ref_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 10_000_000))

        prompt_after = app.strategist.build_messages(state_orc)[0]["content"]
        assert "ORC counter rule v2 HOT RELOADED." in prompt_after
        assert "ORC counter rule v1." not in prompt_after
        assert "HU counter rule." not in prompt_after
    finally:
        app.store.close()


def test_real_sibling_war3_replays_coach_references_if_present() -> None:
    ref_dir = Path("~/ws/war3-replays-coach/reference").expanduser()
    tactics_path = ref_dir / "tactics.md"
    knowledge_path = ref_dir / "knowledge.md"
    if not (tactics_path.is_file() and knowledge_path.is_file()):
        pytest.skip("Sibling war3-replays-coach reference files not present on this machine")

    loader = ExternalReferenceLoader(
        [
            ExternalReferenceConfig(
                path=str(tactics_path),
                include_sections=[
                    "通用骨架",
                    "对人族",
                    "对兽族",
                    "对不死",
                    "内战",
                    "被 TR 怎么打",
                    "雇佣兵",
                ],
                exclude_sections=["待验证"],
                max_chars=4000,
                matchup_aware=True,
            ),
            ExternalReferenceConfig(
                path=str(knowledge_path),
                include_sections=["暗夜门槛速查", "人口与维护费", "暗夜可复用规则", "对手种族专项"],
                max_chars=3200,
                matchup_aware=True,
            ),
        ]
    )

    rendered_orc = loader.render_for_match("orc", player_race="night_elf")
    assert rendered_orc.startswith(EXPECTED_HEADER)
    assert "通用骨架" in rendered_orc
    assert "对兽族" in rendered_orc
    assert "暗夜门槛速查" in rendered_orc
    assert "人口与维护费" in rendered_orc
    assert "对人族" not in rendered_orc
    assert "对不死" not in rendered_orc
    assert "内战（NE vs NE）" not in rendered_orc
    assert "证据表" not in rendered_orc
    assert "如何审阅与修改本文件" not in rendered_orc
