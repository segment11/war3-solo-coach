from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from war3_solo_coach.state import (
    ActivityState,
    AlertPriority,
    CampStatus,
    CreepCampState,
    GameState,
    HeroState,
    KnowledgeBase,
    KnowledgeSection,
    MinimapEvent,
    OpponentPosture,
    QuickResponseEvent,
    SessionStore,
    UpkeepLevel,
    VoiceAlert,
    load_knowledge,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Domain Models Tests
# ---------------------------------------------------------------------------


def test_game_state_phase_and_day_night_cycle():
    state = GameState()
    assert state.in_game is False
    assert state.player_race == "night_elf"
    assert state.opponent_posture is OpponentPosture.UNKNOWN
    assert state.activity is ActivityState.UNKNOWN
    assert state.upkeep is UpkeepLevel.UNKNOWN

    # Early phase & Day 1: 0..239
    for sec in (0.0, 120.0, 239.9):
        s = GameState(in_game=True, elapsed_seconds=sec)
        assert s.phase == "early"
        assert s.is_night is False

    # Mid phase & Night 1: 240..479
    for sec in (240.0, 360.0, 479.9):
        s = GameState(in_game=True, elapsed_seconds=sec)
        assert s.phase == "mid"
        assert s.is_night is True

    # Mid phase & Day 2: 480..599.9
    for sec in (480.0, 599.9):
        s = GameState(in_game=True, elapsed_seconds=sec)
        assert s.phase == "mid"
        assert s.is_night is False

    # Late phase: >= 600 (Day 2 until 719.9, Night 2 from 720)
    assert GameState(elapsed_seconds=600.0).phase == "late"
    assert GameState(elapsed_seconds=600.0).is_night is False
    assert GameState(elapsed_seconds=719.9).is_night is False
    assert GameState(elapsed_seconds=720.0).is_night is True


def test_voice_alert_text_for_and_priority_order():
    alert = VoiceAlert(
        rule_id="hero_low_hp",
        priority=AlertPriority.CRITICAL,
        text_en="Hero low HP, pull back!",
        text_zh="英雄残血，立刻拉扯！",
        created_at=185.5,
    )
    assert alert.text_for("zh") == "英雄残血，立刻拉扯！"
    assert alert.text_for("zh-CN") == "英雄残血，立刻拉扯！"
    assert alert.text_for("en") == "Hero low HP, pull back!"
    assert alert.cooldown_seconds == 15.0
    assert alert.cacheable is True
    assert alert.is_question is False
    assert (
        AlertPriority.CRITICAL
        > AlertPriority.PTT_ANSWER
        > AlertPriority.MACRO
        > AlertPriority.STRATEGY
    )


def test_model_validation_bounds():
    hero = HeroState(slot=1, hp_pct=0.75, mana_pct=0.4)
    assert hero.alive is True

    with pytest.raises(ValidationError):
        HeroState(slot=0, hp_pct=0.5, mana_pct=0.5)
    with pytest.raises(ValidationError):
        HeroState(slot=4, hp_pct=0.5, mana_pct=0.5)
    with pytest.raises(ValidationError):
        HeroState(slot=1, hp_pct=-0.01, mana_pct=0.5)
    with pytest.raises(ValidationError):
        HeroState(slot=1, hp_pct=0.5, mana_pct=1.01)

    ev = MinimapEvent(kind="attack_ping", quadrant="natural", x=0.25, y=0.75, confidence=0.9)
    assert ev.confidence == 0.9
    with pytest.raises(ValidationError):
        MinimapEvent(kind="attack_ping", quadrant="center", confidence=1.2)
    with pytest.raises(ValidationError):
        MinimapEvent(kind="invalid_ping", quadrant="center")  # type: ignore[arg-type]

    qr = QuickResponseEvent(
        signal_id="QR_5",
        key="5",
        mode="idle",
        semantic_action="set_posture_fast_tech",
        match_elapsed_s=150.0,
    )
    assert qr.question_id is None
    with pytest.raises(ValidationError):
        QuickResponseEvent(
            signal_id="QR_9",  # type: ignore[arg-type]
            key="9",
            mode="idle",
            semantic_action="noop",
        )


# ---------------------------------------------------------------------------
# Knowledge Loader Tests
# ---------------------------------------------------------------------------


def test_load_real_project_knowledge_and_prompt_isolation():
    kb_path = PROJECT_ROOT / "knowledge" / "war3-solo-coach.md"
    kb = load_knowledge(kb_path)

    assert isinstance(kb, KnowledgeBase)
    assert kb.path == str(kb_path)

    prompt_secs = kb.prompt_sections()
    review_secs = kb.review_sections()

    assert len(prompt_secs) >= 5
    assert all(isinstance(s, KnowledgeSection) and s.tag == "prompt" for s in prompt_secs)
    assert len(review_secs) >= 2
    assert {s.tag for s in review_secs} == {"meta", "review"}

    live_prompt = kb.render_prompt(mode="live")
    replay_prompt = kb.render_prompt(mode="replay")
    assert live_prompt
    assert replay_prompt

    # Prompt sections are present
    assert "教练人格与输出纪律" in live_prompt
    assert "快捷信号与主动提问规则" in live_prompt
    assert "练级路线决策规则" in live_prompt
    assert "生命之树" in live_prompt

    # Review & meta sections must NOT leak into rendered prompts
    assert "审阅规范与证据等级" not in live_prompt
    assert "59 局实证语料统计与局限" not in live_prompt
    assert "修订记录" not in live_prompt
    assert "59 局实证语料统计与局限" not in replay_prompt

    # section_by_title lookup
    found = kb.section_by_title("快捷信号")
    assert found is not None
    assert found.tag == "prompt"
    assert kb.section_by_title("不存在的标题XYZ") is None


def test_load_knowledge_rejects_missing_empty_or_promptless_markdown(tmp_path: Path):
    # Missing file
    with pytest.raises(ValueError):
        load_knowledge(tmp_path / "does_not_exist.md")

    # Empty file
    empty_md = tmp_path / "empty.md"
    empty_md.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_knowledge(empty_md)

    # Only review/meta sections, no [prompt]
    promptless_md = tmp_path / "promptless.md"
    promptless_md.write_text(
        "# Title\n\n## [meta] Meta Notes\n\nSome meta info.\n\n## [review] Review Notes\n\nSome review info.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_knowledge(promptless_md)

    # Empty [prompt] section body
    blank_prompt_md = tmp_path / "blank_prompt.md"
    blank_prompt_md.write_text("## [prompt] Empty Prompt\n\n   \n---\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_knowledge(blank_prompt_md)


def test_load_knowledge_fenced_code_blocks_and_utf8_bom_crlf(tmp_path: Path):
    md_path = tmp_path / "fenced_bom.md"
    content = (
        "\ufeff"
        "## [prompt] Main Rules\r\n"
        "\r\n"
        "Intro line.\r\n"
        "  ```markdown\r\n"
        "## [prompt] fake heading inside backticks\r\n"
        "## untagged heading inside backticks\r\n"
        "  ```\r\n"
        "Still inside Main Rules.\r\n"
        "~~~\r\n"
        "## [review] fake heading inside tildes\r\n"
        "~~~\r\n"
        "Trailing line.\r\n"
        "\r\n"
        "## [review] Real Review\r\n"
        "Review body.\r\n"
    )
    md_path.write_bytes(content.encode("utf-8"))

    kb = load_knowledge(md_path)
    assert len(kb.prompt_sections()) == 1
    assert len(kb.review_sections()) == 1

    main_section = kb.prompt_sections()[0]
    assert main_section.title == "Main Rules"
    assert "## [prompt] fake heading inside backticks" in main_section.body
    assert "## untagged heading inside backticks" in main_section.body
    assert "## [review] fake heading inside tildes" in main_section.body
    assert "Still inside Main Rules." in main_section.body
    assert "Trailing line." in main_section.body

    rendered = kb.render_prompt()
    assert "Review body." not in rendered


# ---------------------------------------------------------------------------
# SQLite SessionStore Tests
# ---------------------------------------------------------------------------


def test_session_store_full_lifecycle_and_weakness_summary(tmp_path: Path):
    db_path = tmp_path / "nested" / "coach.db"

    with SessionStore(db_path) as store:
        # Verify WAL mode is active
        conn = sqlite3.connect(str(db_path))
        try:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert journal_mode.lower() == "wal"
        finally:
            conn.close()

        # 1. Start session
        s1 = store.start_session(player_race="night_elf", map_name="ConcealedHill", enemy_race="orc")
        assert isinstance(s1, int) and s1 >= 1

        # 2. Upsert camp: alive -> cleared_by_me
        camp = CreepCampState(
            camp_id="natural_green",
            tier="green",
            quadrant="natural",
            status=CampStatus.ALIVE,
            last_seen_s=95.0,
        )
        store.upsert_camp(s1, camp)
        camps = store.get_camps(s1)
        assert set(camps.keys()) == {"natural_green"}
        assert camps["natural_green"].status is CampStatus.ALIVE
        assert camps["natural_green"].last_seen_s == 95.0

        updated_camp = camp.model_copy(
            update={"status": CampStatus.CLEARED_BY_ME, "last_seen_s": 142.5}
        )
        store.upsert_camp(s1, updated_camp)
        camps_after = store.get_camps(s1)
        assert len(camps_after) == 1
        assert camps_after["natural_green"].status is CampStatus.CLEARED_BY_ME
        assert camps_after["natural_green"].last_seen_s == 142.5

        # 3. Log QuickResponseEvent
        qr = QuickResponseEvent(
            signal_id="QR_6",
            key="6",
            mode="idle",
            semantic_action="set_posture_early_pressure",
            match_elapsed_s=160.0,
        )
        store.log_event(s1, qr.match_elapsed_s, "quick_response", qr.model_dump())

        # 4. Log alerts & dismiss one
        supply_alert = VoiceAlert(
            rule_id="supply_block",
            priority=AlertPriority.MACRO,
            text_en="Build a Moon Well!",
            text_zh="快补月亮井！",
            created_at=180.0,
        )
        idle_alert = VoiceAlert(
            rule_id="idle_worker",
            priority=AlertPriority.MACRO,
            text_en="Idle wisp!",
            text_zh="有空闲小精灵！",
            created_at=210.0,
        )
        store.log_alert(s1, supply_alert, lang="zh")
        store.log_alert(s1, supply_alert, lang="en")
        store.log_alert(s1, idle_alert, lang="zh")
        store.mark_alert_dismissed(s1, "idle_worker")

        # 5. Finish session (preserving enemy_race when None)
        store.finish_session(s1, result="loss", notes="Late T2 against FS+HH")

        # 6. Additional sessions to verify recent_weakness_summary filtering & limit
        s2 = store.start_session(player_race="night_elf", map_name="AutumnLeaves", enemy_race="orc")
        store.log_alert(s2, supply_alert, lang="zh")
        store.log_alert(
            s2,
            VoiceAlert(
                rule_id="floating_gold",
                priority=AlertPriority.MACRO,
                text_en="Spend gold",
                text_zh="余钱太多，花钱！",
                created_at=320.0,
            ),
            lang="zh",
        )
        store.finish_session(s2, result="win")

        # Different enemy race (same player_race)
        s3 = store.start_session(player_race="night_elf", map_name="LastRefuge", enemy_race="undead")
        store.log_alert(s3, idle_alert, lang="zh")
        store.log_alert(s3, idle_alert, lang="zh")
        store.log_alert(s3, idle_alert, lang="zh")
        store.finish_session(s3, result="win")

        # Different player race (should not bleed into night_elf summary)
        s4 = store.start_session(player_race="undead", map_name="ConcealedHill", enemy_race="orc")
        store.log_alert(s4, supply_alert, lang="zh")
        store.finish_session(s4, result="win")

        # Summary across all night_elf sessions (s1, s2, s3)
        all_ne = store.recent_weakness_summary("night_elf")
        assert all_ne == {
            "idle_worker": 4,
            "supply_block": 3,
            "floating_gold": 1,
        }
        assert list(all_ne.keys()) == ["idle_worker", "supply_block", "floating_gold"]

        # Summary filtered by enemy_race="orc" (s1, s2)
        ne_vs_orc = store.recent_weakness_summary("night_elf", enemy_race="orc")
        assert ne_vs_orc == {
            "supply_block": 3,
            "floating_gold": 1,
            "idle_worker": 1,
        }

        # Limit to most recent 1 night_elf vs orc session (only s2)
        ne_vs_orc_last1 = store.recent_weakness_summary(
            "night_elf", enemy_race="orc", limit_sessions=1
        )
        assert ne_vs_orc_last1 == {
            "floating_gold": 1,
            "supply_block": 1,
        }

    # Verify persisted rows directly via sqlite3 after context manager close
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        sess_row = conn.execute("SELECT * FROM sessions WHERE id = ?", (s1,)).fetchone()
        assert sess_row["enemy_race"] == "orc"
        assert sess_row["result"] == "loss"
        assert sess_row["ended_at"] is not None
        assert sess_row["notes"] == "Late T2 against FS+HH"

        ev_row = conn.execute("SELECT * FROM match_events WHERE session_id = ?", (s1,)).fetchone()
        assert ev_row["event_type"] == "quick_response"
        assert json.loads(ev_row["payload_json"])["signal_id"] == "QR_6"

        dismissed_rows = conn.execute(
            "SELECT rule_id, dismissed, text FROM alerts WHERE session_id = ? ORDER BY id ASC",
            (s1,),
        ).fetchall()
        assert len(dismissed_rows) == 3
        assert dismissed_rows[0]["text"] == "快补月亮井！"
        assert dismissed_rows[0]["dismissed"] == 0
        assert dismissed_rows[1]["text"] == "Build a Moon Well!"
        assert dismissed_rows[2]["rule_id"] == "idle_worker"
        assert dismissed_rows[2]["dismissed"] == 1
    finally:
        conn.close()


def test_session_store_fk_constraints_memory_db_limits_and_latest_dismiss(tmp_path: Path):
    # 1. In-memory store works cleanly
    with SessionStore(":memory:") as mem_store:
        sid = mem_store.start_session(player_race="undead", map_name="EchoIsles")
        alert1 = VoiceAlert(
            rule_id="supply_block",
            priority=AlertPriority.MACRO,
            text_en="Build a Ziggurat!",
            text_zh="快补通灵塔！",
            created_at=120.0,
        )
        alert2 = alert1.model_copy(update={"created_at": 240.0})
        mem_store.log_alert(sid, alert1, lang="zh")
        mem_store.log_alert(sid, alert2, lang="zh")

        # Only the latest matching alert should be dismissed
        mem_store.mark_alert_dismissed(sid, "supply_block")
        rows = mem_store._conn.execute(
            "SELECT elapsed_s, dismissed FROM alerts WHERE session_id = ? ORDER BY id ASC",
            (sid,),
        ).fetchall()
        assert [(r["elapsed_s"], r["dismissed"]) for r in rows] == [(120.0, 0), (240.0, 1)]

        # Guard limit_sessions <= 0
        assert mem_store.recent_weakness_summary("undead", limit_sessions=0) == {}
        assert mem_store.recent_weakness_summary("undead", limit_sessions=-1) == {}

        # Foreign-key violations raise sqlite3.IntegrityError
        with pytest.raises(sqlite3.IntegrityError):
            mem_store.log_event(999999, 10.0, "quick_response", {"signal_id": "QR_5"})

        with pytest.raises(sqlite3.IntegrityError):
            mem_store.upsert_camp(
                999999,
                CreepCampState(camp_id="c1", tier="green", quadrant="natural"),
            )

        with pytest.raises(sqlite3.IntegrityError):
            mem_store.log_alert(999999, alert1, lang="zh")

    # 2. Verify indexes exist on a file-backed store
    db_path = tmp_path / "indexed.db"
    with SessionStore(db_path):
        pass

    conn = sqlite3.connect(str(db_path))
    try:
        index_names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert "idx_alerts_session_rule" in index_names
        assert "idx_match_events_session" in index_names
    finally:
        conn.close()


def test_knowledge_base_includes_patch_127_delta_and_empirical_ne_rules() -> None:
    kb = load_knowledge(Path(__file__).resolve().parent.parent / "knowledge" / "war3-solo-coach.md")
    rendered = kb.render_prompt("live")
    assert "37.5 木/分" in rendered
    assert "425 金 / 100 木" in rendered
    assert "Reht" in rendered
    assert "1,096 局" in rendered
    assert "被塔 Rush" in rendered
    assert "雇佣兵营地使用铁律" in rendered
    assert "Echo Isles (EI)" in rendered
    # v1.3 SLK & 3,204-player empirical facts
    assert "奇迹古树 (eden, 90金/30木, 60s)" in rendered
    assert "无需墓地可直接从通灵塔升级" in rendered
    assert "1.27 无仪式匕首" in rendered
    assert "牺牲头骨 50金" in rendered
    assert "维护费（Upkeep）与爆人口铁律" in rendered
    assert "伐木机 (`ngir`" in rendered
    assert "轻甲 200%" in rendered
    assert "中甲仅 75%" in rendered


def test_knowledge_base_render_prompt_filters_mode_player_race_and_patch() -> None:
    kb = load_knowledge(Path(__file__).resolve().parent.parent / "knowledge" / "war3-solo-coach.md")

    live_ne_127 = kb.render_prompt("live", player_race="night_elf", patch="1.27")
    assert "实时屏幕教练模式" in live_ne_127
    assert "录像复盘模式" not in live_ne_127
    assert "### A. 暗夜精灵 (NE)" in live_ne_127
    assert "### B. 不死族 (UD)" not in live_ne_127
    assert "1.27 经典天梯暗夜实证战术规律" in live_ne_127

    live_ne_20 = kb.render_prompt("live", player_race="night_elf", patch="2.0+")
    assert "### A. 暗夜精灵 (NE)" in live_ne_20
    assert "### B. 不死族 (UD)" not in live_ne_20
    assert "1.27 经典天梯暗夜实证战术规律" not in live_ne_20

    live_ud_127 = kb.render_prompt("live", player_race="undead", patch="1.27")
    assert "### B. 不死族 (UD)" in live_ud_127
    assert "### A. 暗夜精灵 (NE)" not in live_ud_127
    assert "录像复盘模式" not in live_ud_127

    replay_all = kb.render_prompt("replay")
    assert "录像复盘模式" in replay_all
    assert "实时屏幕教练模式" not in replay_all
    assert "### A. 暗夜精灵 (NE)" in replay_all
    assert "### B. 不死族 (UD)" in replay_all


def test_knowledge_base_render_prompt_filter_edge_cases() -> None:
    kb = KnowledgeBase(
        path="in_memory.md",
        sections=[
            KnowledgeSection(
                tag="prompt",
                title="Edge Section",
                body=(
                    "\ufeff"
                    "1. **实时屏幕教练模式（Live Screen-Only）**：\n"
                    "   - Live bullet.\n"
                    "2. **录像复盘模式（Replay Review）**：\n"
                    "   - Replay bullet.\n"
                    "\n"
                    "```markdown\n"
                    "### B. 不死族 (UD)\n"
                    "#### 1.27 经典 fake inside fence\n"
                    "Keep unindented fence after skipped numbered item.\n"
                    "```\n"
                    "\n"
                    "Trailing general paragraph.\n"
                    "\n"
                    "### A. 暗夜精灵（NE）\n"
                    "NE full-width parens body.\n"
                    "#### 1.27 经典 NE Stats\n"
                    "Only for 1.27.\n"
                    "### B. 不死族（UD）\n"
                    "UD full-width parens body.\n"
                    "### C. 对兽族 vs ORC Matchup Note\n"
                    "Shared matchup heading stays.\n"
                    "### D. 人族与兽族 Mixed Note\n"
                    "Multi-race heading stays.\n"
                    "### E. Human（HU）Guide\n"
                    "HU guide body.\n"
                ),
            )
        ],
    )

    ne_20 = kb.render_prompt("live", player_race="night_elf", patch="2.0.3")
    assert "Live bullet." in ne_20
    assert "Replay bullet." not in ne_20
    assert "Keep unindented fence after skipped numbered item." in ne_20
    assert "Trailing general paragraph." in ne_20
    assert "NE full-width parens body." in ne_20
    assert "Only for 1.27." not in ne_20
    assert "UD full-width parens body." not in ne_20
    assert "HU guide body." not in ne_20
    assert "Shared matchup heading stays." in ne_20
    assert "Multi-race heading stays." in ne_20

    hu_127 = kb.render_prompt("live", player_race="human", patch="1.27")
    assert "HU guide body." in hu_127
    assert "NE full-width parens body." not in hu_127
    assert "UD full-width parens body." not in hu_127

    unknown_race = kb.render_prompt("live", player_race="random_mystery", patch="1.27")
    assert "NE full-width parens body." in unknown_race
    assert "UD full-width parens body." in unknown_race
    assert "HU guide body." in unknown_race
