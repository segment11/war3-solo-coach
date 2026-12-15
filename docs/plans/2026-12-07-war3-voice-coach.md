# Warcraft III 1v1 AI Voice Coach Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** First build a Classic 1.26–1.28 `.w3g` Replay Corpus Analyzer (Phase 0) to mine empirical 1v1 matchup timings, rush signatures, and counter-checklists from real replays for joint review; then build the Windows-targeted, screen-only Warcraft III 1v1 AI Voice Coach (Phase 1) powered by those validated checklists.

**Architecture:** Phase 0 decodes Classic `.w3g` binary/zlib action streams in pure Python, clusters opponent openings/rushes across matchups, and generates a Markdown review report + draft YAML playbook. Phase 1 runs a two-tier hybrid live coach: Tier 1 executes local 1–2 Hz HUD/minimap/auto-scout CV + deterministic macro reflexes with cached audio (<50ms, $0); Tier 2 runs an async pluggable OpenAI-compatible/Gemini/Ollama VLM triggered by auto-scout, periodic timer, scout hotkey (`F8`), or push-to-talk (`V`).

**Tech Stack:** Python 3.11+, `uv`, `pydantic`, `pyyaml`, `zlib`/`struct` (stdlib `.w3g` parser), `opencv-python-headless`, `numpy`, `Pillow`, `mss`, `httpx`, `edge-tts`, `pyttsx3`, `sounddevice`, `soundfile`, `pynput`, `pytest`, `pytest-asyncio`, PyInstaller (Windows packaging).

---

## Phase 0: Project Scaffolding & Classic `.w3g` Replay Knowledge Pipeline

> **Milestone Gate after Task 0C:** Run `war3-solo-coach analyze-replays <your_replays_dir>` on Classic 1.26–1.28 `.w3g` replays, review `reports/undead_replay_report.md` together, and finalize `playbooks/undead.yaml` before executing Phase 1.

### Task 1: Project Scaffolding, Dependencies & Config Models

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `config.example.yaml`
- Create: `src/war3_solo_coach/__init__.py`
- Create: `src/war3_solo_coach/config.py`
- Test: `tests/test_config.py`

**Step 1: Create `.gitignore` and `pyproject.toml`**

`.gitignore`:
```gitignore
__pycache__/
*.pyc
.venv/
.pytest_cache/
dist/
build/
*.spec
logs/
cache/
config.yaml
calibration_preview.png
zed-vs-vscode.md
```

`pyproject.toml`:
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "war3-solo-coach"
version = "0.1.0"
description = "Real-time screen-only AI voice coach for Warcraft III 1v1"
requires-python = ">=3.11"
dependencies = [
    "pydantic>=2.7",
    "pyyaml>=6.0",
    "numpy>=1.26",
    "opencv-python-headless>=4.9",
    "pillow>=10.3",
    "mss>=9.0",
    "httpx>=0.27",
    "edge-tts>=6.1",
    "pyttsx3>=2.90",
    "sounddevice>=0.4.6",
    "soundfile>=0.12.1",
    "pynput>=1.7.6",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "respx>=0.21",
]
windows-build = [
    "pyinstaller>=6.6",
]

[project.scripts]
war3-solo-coach = "war3_solo_coach.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"

[tool.hatch.build.targets.wheel]
packages = ["src/war3_solo_coach"]
```

**Step 2: Write the failing test**

`tests/test_config.py`:
```python
from pathlib import Path
from war3_solo_coach.config import AppConfig, load_config


def test_load_config_defaults_and_env_override(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
language: zh
race: undead
profile: profiles/classic_16x9.yaml
vlm:
  provider: openai_compat
  base_url: https://generativelanguage.googleapis.com/v1beta/openai/
  model: gemini-2.0-flash
  api_key_env: WAR3_SOLO_COACH_API_KEY
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("WAR3_SOLO_COACH_API_KEY", "test-secret-key")

    cfg = load_config(cfg_file)
    assert isinstance(cfg, AppConfig)
    assert cfg.language == "zh"
    assert cfg.race == "undead"
    assert cfg.vlm.resolve_api_key() == "test-secret-key"
    assert cfg.capture.fps == 2.0
    assert cfg.speech.ttl_seconds == 4.0
```

**Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'war3_solo_coach'`

**Step 4: Implement `src/war3_solo_coach/config.py` and `config.example.yaml`**

`src/war3_solo_coach/__init__.py`:
```python
"""Warcraft III 1v1 real-time AI voice coach."""
```

`src/war3_solo_coach/config.py`:
```python
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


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
    timeout_seconds: float = 6.0

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        return os.environ.get(self.api_key_env, "")


class SpeechConfig(BaseModel):
    tts_engine: Literal["edge", "pyttsx3", "console"] = "edge"
    voice_en: str = "en-US-AriaNeural"
    voice_zh: str = "zh-CN-XiaoxiaoNeural"
    ttl_seconds: float = 4.0
    cache_dir: str = "cache/voices"
    stt_base_url: str | None = None
    stt_model: str = "whisper-1"
    ptt_hotkey: str = "v"
    scout_hotkey: str = "f8"


class AppConfig(BaseModel):
    language: Literal["en", "zh"] = "en"
    race: str = "undead"
    profile: str = "profiles/classic_16x9.yaml"
    playbook_dir: str = "playbooks"
    log_dir: str = "logs"
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)


def load_config(path: str | Path) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
```

`config.example.yaml`:
```yaml
language: en                  # "en" or "zh"
race: undead
profile: profiles/classic_16x9.yaml
playbook_dir: playbooks
log_dir: logs

capture:
  fps: 2.0
  window_title_keywords: ["Warcraft III", "War3"]
  jpeg_max_width: 768
  jpeg_quality: 70

vlm:
  enabled: true
  provider: openai_compat     # or "ollama"
  base_url: https://generativelanguage.googleapis.com/v1beta/openai/
  model: gemini-2.0-flash
  api_key_env: WAR3_SOLO_COACH_API_KEY
  periodic_interval_seconds: 25.0
  min_match_seconds_for_periodic: 120.0
  timeout_seconds: 6.0

speech:
  tts_engine: edge            # "edge", "pyttsx3", or "console"
  voice_en: en-US-AriaNeural
  voice_zh: zh-CN-XiaoxiaoNeural
  ttl_seconds: 4.0
  cache_dir: cache/voices
  ptt_hotkey: v
  scout_hotkey: f8
```

**Step 5: Run tests & commit**

Run: `uv sync --extra dev && uv run pytest tests/test_config.py -v`
Expected: PASS (1 passed)

```bash
git add .gitignore pyproject.toml config.example.yaml src/war3_solo_coach/__init__.py src/war3_solo_coach/config.py tests/test_config.py
git commit -m "chore: scaffold war3-solo-coach package and pydantic config"
```

---

### Task 0B: Classic 1.26–1.28 `.w3g` Binary Parser & Object ID Registry

**Files:**
- Create: `src/war3_solo_coach/replays/__init__.py`
- Create: `src/war3_solo_coach/replays/objects.py`
- Create: `src/war3_solo_coach/replays/parser.py`
- Test: `tests/test_w3g_parser.py`

**Step 1: Write the failing test (builds a synthetic valid Classic 1.26 `.w3g` binary in memory)**

`tests/test_w3g_parser.py`:
```python
import struct
import zlib
from pathlib import Path

from war3_solo_coach.replays.objects import lookup_object
from war3_solo_coach.replays.parser import parse_w3g


def _build_minimal_classic_w3g(path: Path) -> None:
    # Build minimal decompressed replay stream:
    # Host record (0x00) + GameName + EncodedSettings + PlayerCount + GameType + SlotRecord (0x19) + TimeSlot (0x1F)
    body = bytearray()
    body += b"\x00\x00\x00\x00"  # unknown 4 bytes
    body += b"\x00" + b"\x01" + b"Happy\x00" + b"\x01\x00"  # host player id=1, custom data len=1
    body += b"1v1 Test\x00\x00"  # game name + null byte
    body += b"\x00"  # empty encoded map settings terminator
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"  # player count, type, lang
    # Additional player id=2 (Lyn)
    body += b"\x16" + b"\x02" + b"Lyn\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"
    # GameStartRecord (0x19): num_data_bytes, num_slots=2, 2x 9-byte slot records, random_seed+select_mode+start_spots
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x08, 1, 100])  # player 1, Undead (0x08)
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x02, 1, 100])  # player 2, Orc (0x02)
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload
    # TimeSlot (0x1F) at +15000ms: Player 1 builds Altar of Darkness ('uaod') at (1000.0, 2000.0)
    # Action 0x11: ability_flags(2) + item_id(4, reversed LE) + unknownA(4) + unknownB(4) + x(float32) + y(float32)
    act_p1 = b"\x11" + b"\x00\x00" + b"doau" + b"\x00\x00\x00\x00\x00\x00\x00\x00" + struct.pack("<ff", 1000.0, 2000.0)
    cmd_p1 = bytes([1]) + struct.pack("<H", len(act_p1)) + act_p1
    # Player 2 builds Barracks ('obar') at (4000.0, 4000.0)
    act_p2 = b"\x11" + b"\x00\x00" + b"rabo" + b"\x00\x00\x00\x00\x00\x00\x00\x00" + struct.pack("<ff", 4000.0, 4000.0)
    cmd_p2 = bytes([2]) + struct.pack("<H", len(act_p2)) + act_p2
    ts_payload = struct.pack("<H", 15000) + cmd_p1 + cmd_p2
    body += b"\x1f" + struct.pack("<H", len(ts_payload)) + ts_payload
    body += b"\x17" + struct.pack("<I", 1) + bytes([2]) + struct.pack("<II", 1, 0)  # player 2 leaves

    uncompressed = bytes(body)
    compressed = zlib.compress(uncompressed)
    block_hdr = struct.pack("<HHI", len(compressed), len(uncompressed), 0)
    data = block_hdr + compressed

    header = bytearray(68)
    header[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIIII", header, 28, 68, len(data) + 68, 1, len(uncompressed), 1, 0)
    header[48:52] = b"PX3W"  # W3XP reversed
    struct.pack_into("<IHHI", header, 52, 26, 6059, 0, 15000)
    path.write_bytes(bytes(header) + data)


def test_parse_classic_w3g_extracts_players_races_and_build_actions(tmp_path: Path):
    assert lookup_object("uaod").name == "Altar of Darkness"
    assert lookup_object("obar").race == "orc"

    rep_path = tmp_path / "sample.w3g"
    _build_minimal_classic_w3g(rep_path)

    replay = parse_w3g(rep_path)
    assert replay.patch_version == 26
    assert len(replay.players) == 2
    by_name = {p.name: p for p in replay.players}
    assert by_name["Happy"].race == "undead"
    assert by_name["Lyn"].race == "orc"
    assert any(a.object_id == "uaod" and a.time_ms == 15000 for a in replay.actions)
    assert any(a.object_id == "obar" and a.time_ms == 15000 for a in replay.actions)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_w3g_parser.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Implement `objects.py` and `parser.py`**

- `src/war3_solo_coach/replays/objects.py`: Complete Classic War3 1.26–1.28 4-char object dictionary covering all 4 races (`undead`, `orc`, `human`, `night_elf`, `neutral`) across categories (`building`, `unit`, `hero`, `upgrade`, `item`, `tech`), with `lookup_object(code: str) -> ObjectMeta | None`.
- `src/war3_solo_coach/replays/parser.py`:
  - Validates 68-byte Classic `.w3g` header (`W3XP` / `WAR3`, version 1).
  - Decompresses all `zlib` blocks (supporting raw/incomplete final block gracefully).
  - Parses host player, additional `0x16` player records, encoded map settings (extracting `map_name`), `0x19` GameStartRecord slot races (`0x01` human, `0x02` orc, `0x04` night_elf, `0x08` undead, `0x20` random), `0x1E`/`0x1F` TimeSlot action chunks (`0x10`, `0x11`, `0x12`, `0x13`, `0x14`, `0x16`, `0x17`, `0x18`, `0x19`, `0x1A`, `0x1B`, `0x1C`, `0x1D`, `0x1E`, `0x61`, `0x66`, `0x67`, `0x68`), and `0x17` leave records to infer winner/loser.
  - Note on random race (`0x20`): automatically resolves actual race from the first race-specific building/unit action in the replay!
  - Returns a clean Pydantic `ParsedReplay(file, patch_version, map_name, duration_ms, players, actions, winner_player_id)`.

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_w3g_parser.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/replays/__init__.py src/war3_solo_coach/replays/objects.py src/war3_solo_coach/replays/parser.py tests/test_w3g_parser.py
git commit -m "feat: add pure-Python Classic 1.26-1.28 .w3g binary parser and object registry"
```

---

### Task 0C: Replay Corpus Miner, Archetype Classifier & Report/Checklist Generator

**Files:**
- Create: `src/war3_solo_coach/replays/miner.py`
- Create: `src/war3_solo_coach/replays/report.py`
- Create: `src/war3_solo_coach/cli.py` (initial `analyze-replays` subcommand)
- Test: `tests/test_replay_miner.py`

**Step 1: Write the failing test**

`tests/test_replay_miner.py`:
```python
from pathlib import Path

from war3_solo_coach.replays.miner import ReplayCorpusMiner
from war3_solo_coach.replays.parser import ParsedAction, ParsedPlayer, ParsedReplay
from war3_solo_coach.replays.report import render_markdown_report, export_draft_playbook


def _make_ud_vs_orc_replay(idx: int, orc_rush: bool) -> ParsedReplay:
    actions = [
        ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="uaod", x=500, y=500),
        ParsedAction(time_ms=18_000, player_id=1, kind="build", object_id="usep", x=600, y=500),
        ParsedAction(time_ms=65_000, player_id=1, kind="build", object_id="utom", x=550, y=600),
        ParsedAction(time_ms=120_000, player_id=1, kind="train", object_id="Udea"),
        ParsedAction(time_ms=195_000, player_id=1, kind="tech", object_id="unp1"),
    ]
    if orc_rush:
        actions += [
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="obar", x=4500, y=4500),
            ParsedAction(time_ms=70_000, player_id=2, kind="train", object_id="Ofar"),
            ParsedAction(time_ms=135_000, player_id=2, kind="build", object_id="owtw", x=1100, y=1000),  # forward tower near UD
            ParsedAction(time_ms=140_000, player_id=1, kind="upgrade", object_id="uzg2"),  # UD Nerubian response
        ]
    else:
        actions += [
            ParsedAction(time_ms=20_000, player_id=2, kind="build", object_id="oalt", x=4500, y=4500),
            ParsedAction(time_ms=75_000, player_id=2, kind="train", object_id="Obla"),
            ParsedAction(time_ms=240_000, player_id=2, kind="tech", object_id="ostr"),
        ]

    return ParsedReplay(
        file=f"rep_{idx}.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=720_000,
        players=[
            ParsedPlayer(player_id=1, name="Happy", race="undead"),
            ParsedPlayer(player_id=2, name="Lyn", race="orc"),
        ],
        actions=actions,
        winner_player_id=1,
    )


def test_miner_groups_matchups_detects_orc_rush_and_exports_report(tmp_path: Path):
    replays = [_make_ud_vs_orc_replay(0, orc_rush=True), _make_ud_vs_orc_replay(1, orc_rush=False)]
    summary = ReplayCorpusMiner(target_race="undead").analyze(replays)

    assert "orc" in summary.matchups
    orc_stats = summary.matchups["orc"]
    assert orc_stats.games == 2
    assert "tower_rush" in orc_stats.opponent_archetypes
    assert "nerubian_tower" in orc_stats.response_timings or "uzg2" in orc_stats.building_timings

    md = render_markdown_report(summary)
    assert "UD vs ORC" in md
    assert "tower_rush" in md

    draft_yaml = tmp_path / "undead.draft.yaml"
    export_draft_playbook(summary, draft_yaml)
    assert draft_yaml.exists()
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_replay_miner.py -v`
Expected: FAIL

**Step 3: Implement `miner.py`, `report.py`, and `analyze-replays` CLI command**

- `miner.py`:
  - Extracts per-game hero order, first-occurrence building/tech/upgrade timestamps, unit counts by minute, and opponent base centroid (from first 3 buildings).
  - Classifies opponent opening archetypes per race (e.g., Orc: `tower_rush`, `fs_hh_pressure`, `bm_standard`, `fast_tech`; Human: `fast_expo`, `tower_rush`, `am_tech`; Night Elf: `huntress_aow_rush`, `dh_standard`, `kotg_pressure`; Undead: `ghoul_garg_pressure`, `fiend_standard`).
  - Computes p25 / median / p75 timing distributions overall and broken down by winning games and vs rush archetypes.
- `report.py`:
  - Renders a rich Markdown review report (`reports/<race>_replay_report.md`) with timing tables, archetype frequencies, early rush tells, and winning counter-timings so user + AI can discuss and refine the checklist together.
  - Exports a starter `playbooks/<race>.draft.yaml` compatible with Phase 1's `RacePlaybook` schema.
- `cli.py`: Adds `war3-solo-coach analyze-replays <dir> --race undead --report reports/undead_replay_report.md --draft playbooks/undead.draft.yaml`.

**Step 4: Run tests & commit**

Run: `uv run pytest tests/test_replay_miner.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/replays/miner.py src/war3_solo_coach/replays/report.py src/war3_solo_coach/cli.py tests/test_replay_miner.py
git commit -m "feat: add replay corpus miner, rush classifier, and matchup report CLI"
```

---

## Phase 1: Live Screen-Only Two-Tier Voice Coach

> Execute Phase 1 after reviewing `reports/undead_replay_report.md` and finalizing `playbooks/undead.yaml`.

---

### Task 2: Domain Models & Undead YAML Playbook Engine

**Files:**
- Create: `src/war3_solo_coach/state/__init__.py`
- Create: `src/war3_solo_coach/state/models.py`
- Create: `src/war3_solo_coach/state/playbook.py`
- Create: `playbooks/undead.yaml`
- Test: `tests/test_state_and_playbook.py`

**Step 1: Write the failing test**

`tests/test_state_and_playbook.py`:
```python
from pathlib import Path
from war3_solo_coach.state.models import GameState, HeroState, UpkeepLevel
from war3_solo_coach.state.playbook import load_playbook


def test_undead_playbook_fires_due_checkpoints_once():
    pb = load_playbook(Path("playbooks/undead.yaml"))
    assert pb.race == "undead"
    assert len(pb.checkpoints) >= 5

    fired: set[str] = set()
    state = GameState(
        in_game=True,
        elapsed_seconds=135.0,
        gold=180,
        lumber=90,
        food_used=16,
        food_max=20,
        upkeep=UpkeepLevel.NONE,
        heroes=[HeroState(slot=1, hp_pct=1.0, mana_pct=1.0, alive=True)],
    )
    due = pb.due_checkpoints(state, fired)
    assert any(cp.id == "dk_rod_creep" for cp in due)
    for cp in due:
        fired.add(cp.id)

    assert pb.due_checkpoints(state, fired) == []
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_state_and_playbook.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Implement models, playbook loader, and `playbooks/undead.yaml`**

`src/war3_solo_coach/state/__init__.py`:
```python
"""Game state models, match tracker, and race playbooks."""
```

`src/war3_solo_coach/state/models.py`:
```python
from __future__ import annotations

from enum import IntEnum, StrEnum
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


class HeroState(BaseModel):
    slot: int
    hp_pct: float = Field(ge=0.0, le=1.0)
    mana_pct: float = Field(ge=0.0, le=1.0)
    alive: bool = True


class MinimapEvent(BaseModel):
    kind: str  # "attack_ping" | "enemy_blip"
    quadrant: str  # "main" | "natural" | "center" | "enemy"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class GameState(BaseModel):
    in_game: bool = False
    elapsed_seconds: float = 0.0
    enemy_race: str | None = None
    gold: int | None = None
    lumber: int | None = None
    food_used: int | None = None
    food_max: int | None = None
    upkeep: UpkeepLevel = UpkeepLevel.UNKNOWN
    heroes: list[HeroState] = Field(default_factory=list)
    minimap_events: list[MinimapEvent] = Field(default_factory=list)
    viewport_enemy_spotted: bool = False
    floating_gold_seconds: float = 0.0

    @property
    def phase(self) -> str:
        if self.elapsed_seconds < 240:
            return "early"
        if self.elapsed_seconds < 600:
            return "mid"
        return "late"


class VoiceAlert(BaseModel):
    rule_id: str
    priority: AlertPriority
    text_en: str
    text_zh: str
    created_at: float
    cooldown_seconds: float = 15.0
    cacheable: bool = True

    def text_for(self, lang: str) -> str:
        return self.text_zh if lang == "zh" else self.text_en
```

`src/war3_solo_coach/state/playbook.py`:
```python
from __future__ import annotations

from pathlib import Path
import yaml
from pydantic import BaseModel, Field

from war3_solo_coach.state.models import GameState


class PlaybookCheckpoint(BaseModel):
    id: str
    trigger_seconds: float
    window_seconds: float = 25.0
    min_food: int | None = None
    max_food: int | None = None
    text_en: str
    text_zh: str


class RacePlaybook(BaseModel):
    race: str
    name: str
    supply_building_en: str
    supply_building_zh: str
    strategist_summary: str
    matchups: dict[str, str] = Field(default_factory=dict)
    checkpoints: list[PlaybookCheckpoint] = Field(default_factory=list)

    def matchup_hint(self, enemy_race: str | None) -> str:
        if not enemy_race:
            return "Enemy race unknown—identify enemy race and early rush/expo signals first."
        return self.matchups.get(enemy_race.lower(), "")

    def due_checkpoints(self, state: GameState, fired_ids: set[str]) -> list[PlaybookCheckpoint]:
        due: list[PlaybookCheckpoint] = []
        for cp in self.checkpoints:
            if cp.id in fired_ids:
                continue
            if not (cp.trigger_seconds <= state.elapsed_seconds <= cp.trigger_seconds + cp.window_seconds):
                continue
            if cp.min_food is not None and (state.food_used is None or state.food_used < cp.min_food):
                continue
            if cp.max_food is not None and (state.food_used is None or state.food_used > cp.max_food):
                continue
            due.append(cp)
        return due


def load_playbook(path: str | Path) -> RacePlaybook:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return RacePlaybook.model_validate(raw)
```

`playbooks/undead.yaml`:
```yaml
race: undead
name: "Undead Standard DK + Lich + Fiends/Statues"
supply_building_en: "Build Ziggurat"
supply_building_zh: "补通灵塔"
strategist_summary: >
  Standard 1v1 Undead: Ted Fiends / DK first into Halls of the Dead (Tier 2),
  Lich + Slaughterhouse + 2 Obsidian Statues, then Black Citadel (Tier 3) for
  Orb of Corruption and Destroyers. Key win conditions: keep Acolytes safe behind
  tight Ziggurat wall-off + Nerubian Tower, hold 50 food to bank gold before
  breaking upkeep, scout mid-game with a Shade, sync Coil + Nova + Orb Fiends.

matchups:
  orc: >
    1:30-3:00 watch for Blademaster Acolyte harass (Ziggurat wall + Dust) or
    Far Seer + Headhunter / Peon Tower Rush (immediate Nerubian Tower + pull Ghouls).
    4:00-5:30 respect Raider Ensnare + Shadow Hunter Hex timing; prioritize Statues + Tier 3 Orb/Destroyers.
  human: >
    Watch for early Fast Expo with Militia/Towers (cancel greed, pressure with DK + Fiends + Rod)
    or AM Water Elemental harass. Mid-game vs Casters/Breakers: rush Tier 3 Destroyers + Orb.
  night_elf: >
    Watch for early DH/KOTG harass on Acolytes and AoW creeping. Vs Dryads/Bears: tight Fiend/Statue
    timing and Tier 3 Orb + Abom/Destroyer transition; carry Dust vs Shadowmeld.
  undead: >
    Mirror DK/Fiend/Statue timing war: prioritize creeping DK level 3, timely Lich + Orb,
    avoid feeding Fiends to Coil+Nova, watch for early Ghoul/Gargoyle pressure.

checkpoints:
  - id: opening_shop_graveyard
    trigger_seconds: 65
    text_en: "Drop Tomb of Relics and Graveyard"
    text_zh: "造商店和坟场"
  - id: dk_rod_creep
    trigger_seconds: 125
    text_en: "Death Knight out, buy Rod and creep"
    text_zh: "DK出炉，买骷髅棒练级"
  - id: tier2_tech
    trigger_seconds: 195
    text_en: "Check Tier 2 Halls of the Dead timing"
    text_zh: "检查升二本时机"
  - id: tier2_lich_slaughterhouse
    trigger_seconds: 325
    text_en: "Tier 2 timing: Lich, Slaughterhouse, and Statues"
    text_zh: "二本时间点：出巫妖、屠宰场和雕像"
  - id: shade_scout
    trigger_seconds: 390
    text_en: "Make a Shade to track enemy army"
    text_zh: "出个阴影盯紧对面主力"
  - id: tier3_orb
    trigger_seconds: 465
    text_en: "Consider Tier 3 for Orb and Destroyers"
    text_zh: "准备升三本拿腐球和毁灭"
```

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_state_and_playbook.py -v`
Expected: PASS (1 passed)

```bash
git add playbooks/undead.yaml src/war3_solo_coach/state/ tests/test_state_and_playbook.py
git commit -m "feat: add game state models and Undead YAML playbook engine"
```

---

### Task 3: HUD Profiles, ROI Cropper & Offline Replay FrameSource

**Files:**
- Create: `profiles/classic_16x9.yaml`
- Create: `profiles/classic_4x3.yaml`
- Create: `profiles/reforged_16x9.yaml`
- Create: `src/war3_solo_coach/capture/__init__.py`
- Create: `src/war3_solo_coach/capture/base.py`
- Create: `src/war3_solo_coach/capture/replay.py`
- Test: `tests/test_capture.py`

**Step 1: Write the failing test**

`tests/test_capture.py`:
```python
from pathlib import Path
import cv2
import numpy as np

from war3_solo_coach.capture.base import load_hud_profile
from war3_solo_coach.capture.replay import ImageDirFrameSource


def test_hud_profile_crops_and_image_dir_replay(tmp_path: Path):
    profile = load_hud_profile(Path("profiles/classic_16x9.yaml"))
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[:, :] = (10, 20, 30)
    cv2.imwrite(str(tmp_path / "001.png"), img)
    cv2.imwrite(str(tmp_path / "002.png"), img)

    src = ImageDirFrameSource(tmp_path, fps=2.0)
    frame1 = src.grab()
    assert frame1 is not None
    assert frame1.shape == (1080, 1920, 3)

    gold_crop = profile.crop(frame1, "gold")
    assert gold_crop.shape[0] > 0 and gold_crop.shape[1] > 0

    assert src.grab() is not None
    assert src.grab() is None
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_capture.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Implement `capture/base.py`, `capture/replay.py`, and HUD profiles**

`src/war3_solo_coach/capture/__init__.py`:
```python
"""Screen and offline replay frame capture adapters."""
```

`src/war3_solo_coach/capture/base.py`:
```python
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, Field


class NormalizedROI(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1 = max(0, min(width - 1, int(round(self.x * width))))
        y1 = max(0, min(height - 1, int(round(self.y * height))))
        x2 = max(x1 + 1, min(width, int(round((self.x + self.w) * width))))
        y2 = max(y1 + 1, min(height, int(round((self.y + self.h) * height))))
        return x1, y1, x2, y2


class HUDProfile(BaseModel):
    name: str
    rois: dict[str, NormalizedROI]

    def crop(self, frame_bgr: np.ndarray, roi_name: str) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.rois[roi_name].to_pixels(w, h)
        return frame_bgr[y1:y2, x1:x2]

    def draw_debug_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        for name, roi in self.rois.items():
            x1, y1, x2, y2 = roi.to_pixels(w, h)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, name, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return out


class FrameSource(Protocol):
    def grab(self) -> np.ndarray | None: ...
    def close(self) -> None: ...


def load_hud_profile(path: str | Path) -> HUDProfile:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return HUDProfile.model_validate(raw)
```

`src/war3_solo_coach/capture/replay.py`:
```python
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


class ImageDirFrameSource:
    def __init__(self, directory: str | Path, fps: float = 2.0) -> None:
        self.files = sorted(
            p for p in Path(directory).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        self.fps = fps
        self._idx = 0

    def grab(self) -> np.ndarray | None:
        if self._idx >= len(self.files):
            return None
        img = cv2.imread(str(self.files[self._idx]), cv2.IMREAD_COLOR)
        self._idx += 1
        return img

    def close(self) -> None:
        return None


class VideoFrameSource:
    def __init__(self, video_path: str | Path, sample_fps: float = 2.0) -> None:
        self._cap = cv2.VideoCapture(str(video_path))
        src_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._stride = max(1, int(round(src_fps / sample_fps)))
        self._frame_num = 0

    def grab(self) -> np.ndarray | None:
        while self._cap.isOpened():
            ok, frame = self._cap.read()
            if not ok:
                return None
            idx = self._frame_num
            self._frame_num += 1
            if idx % self._stride == 0:
                return frame
        return None

    def close(self) -> None:
        self._cap.release()
```

Create `profiles/classic_16x9.yaml`, `profiles/classic_4x3.yaml`, and `profiles/reforged_16x9.yaml` with normalized HUD ROIs (`gold`, `lumber`, `food`, `upkeep`, `minimap`, `hero_1_hp`, `hero_1_mp`, `hero_2_hp`, `hero_2_mp`, `hero_3_hp`, `hero_3_mp`, `viewport`).

**Step 4: Run tests & commit**

Run: `uv run pytest tests/test_capture.py -v`
Expected: PASS

```bash
git add profiles/ src/war3_solo_coach/capture/ tests/test_capture.py
git commit -m "feat: add normalized HUD profiles and offline replay frame sources"
```

---

### Task 4: Local Digit Template Reader, HUD Parser & Anti-Flicker Smoother

**Files:**
- Create: `src/war3_solo_coach/perception/__init__.py`
- Create: `src/war3_solo_coach/perception/digits.py`
- Create: `src/war3_solo_coach/perception/hud.py`
- Create: `src/war3_solo_coach/perception/smoother.py`
- Test: `tests/test_perception.py`

**Step 1: Write the failing test**

`tests/test_perception.py`:
```python
import cv2
import numpy as np

from war3_solo_coach.perception.digits import DigitTemplateReader
from war3_solo_coach.perception.hud import HUDParser
from war3_solo_coach.perception.smoother import StateSmoother
from war3_solo_coach.state.models import GameState, UpkeepLevel


def _render_hud_text(text: str, width: int = 120, height: int = 28) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(img, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def test_digit_reader_parses_gold_and_food():
    reader = DigitTemplateReader.from_opencv_font()
    gold_val, conf = reader.read_int(_render_hud_text("485"))
    assert gold_val == 485
    assert conf > 0.6

    food, fconf = reader.read_fraction(_render_hud_text("36/40"))
    assert food == (36, 40)
    assert fconf > 0.6


def test_smoother_filters_single_frame_glitch():
    smoother = StateSmoother(window=3)
    s1 = GameState(in_game=True, gold=300, lumber=100, food_used=24, food_max=30, upkeep=UpkeepLevel.NONE)
    glitch = GameState(in_game=True, gold=9999, lumber=100, food_used=24, food_max=30, upkeep=UpkeepLevel.NONE)
    s3 = GameState(in_game=True, gold=310, lumber=100, food_used=24, food_max=30, upkeep=UpkeepLevel.NONE)

    smoother.update(s1)
    smoother.update(glitch)
    out = smoother.update(s3)
    assert out.gold == 310
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_perception.py -v`
Expected: FAIL with `ModuleNotFoundError`

**Step 3: Implement `digits.py`, `hud.py`, and `smoother.py`**

Implement:
- `DigitTemplateReader`: grayscale threshold -> connected component horizontal slicing -> resize each glyph to `(16, 24)` -> normalized cross-correlation against `0-9` and `/` templates (can load custom user-calibrated PNG templates from `profiles/glyphs/` or synthesize default templates via OpenCV font). Exposes `read_int(crop_bgr) -> tuple[int | None, float]` and `read_fraction(crop_bgr) -> tuple[tuple[int, int] | None, float]`.
- `HUDParser`: reads `gold`, `lumber`, `food_used/food_max`, `upkeep` (HSV green/yellow/red hue ratio), hero HP/MP bars (green/yellow/red pixel fill ratio for HP, blue pixel fill ratio for MP), and `in_game` confidence check.
- `StateSmoother`: rolling window of 3 frames using median for numeric fields (`gold`, `lumber`, `food_used`, `food_max`) and majority vote for `in_game` & `upkeep`, preserving last valid values when confidence is low.

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_perception.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/perception/digits.py src/war3_solo_coach/perception/hud.py src/war3_solo_coach/perception/smoother.py src/war3_solo_coach/perception/__init__.py tests/test_perception.py
git commit -m "feat: add template digit reader, HUD parser, and anti-flicker smoother"
```

---

### Task 5: Minimap Watcher & Auto-Scout Viewport Detector

**Files:**
- Create: `src/war3_solo_coach/perception/minimap.py`
- Create: `src/war3_solo_coach/perception/scout.py`
- Test: `tests/test_minimap.py`

**Step 1: Write the failing test**

`tests/test_minimap.py`:
```python
import cv2
import numpy as np

from war3_solo_coach.perception.minimap import MinimapWatcher
from war3_solo_coach.perception.scout import AutoScoutDetector


def test_minimap_detects_enemy_blip_and_attack_ping():
    watcher = MinimapWatcher(own_base_quadrant="bottom_left")
    base_map = np.full((128, 128, 3), (30, 50, 30), dtype=np.uint8)
    assert watcher.analyze(base_map) == []

    # Draw bright red enemy cluster in own quadrant (bottom-left)
    alert_map = base_map.copy()
    cv2.circle(alert_map, (24, 104), 5, (0, 0, 255), -1)
    events = watcher.analyze(alert_map)
    assert any(e.kind == "enemy_blip" and e.quadrant == "main" for e in events)


def test_auto_scout_detects_enemy_red_pixels_with_cooldown():
    detector = AutoScoutDetector(cooldown_seconds=15.0)
    empty_vp = np.full((360, 640, 3), (40, 60, 40), dtype=np.uint8)
    assert detector.should_trigger(empty_vp, minimap_events=[], elapsed_seconds=100.0, now=100.0) is False

    scout_vp = empty_vp.copy()
    cv2.rectangle(scout_vp, (200, 120), (260, 145), (0, 0, 255), -1)
    assert detector.should_trigger(scout_vp, minimap_events=[], elapsed_seconds=105.0, now=105.0) is True
    assert detector.should_trigger(scout_vp, minimap_events=[], elapsed_seconds=110.0, now=110.0) is False
    assert detector.should_trigger(scout_vp, minimap_events=[], elapsed_seconds=122.0, now=122.0) is True
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_minimap.py -v`
Expected: FAIL

**Step 3: Implement `src/war3_solo_coach/perception/minimap.py` and `src/war3_solo_coach/perception/scout.py`**

Implement `MinimapWatcher` detecting:
- Red HSV mask (`H < 10 or H > 170`, `S > 150`, `V > 150`) for Ally Color Mode enemy blips -> connected components -> map centroid to `main` / `natural` / `center` / `enemy`.
- Frame-to-frame high-brightness ring diff (`V > 235` transient ring) for under-attack pings.

Implement `AutoScoutDetector` detecting:
- Significant enemy red HP-bar / team-color cluster in the 3D viewport (in Ally Color Mode), OR an early enemy minimap blip in `main`/`natural` before 180s (`elapsed_seconds < 180`), rate-limited by `cooldown_seconds` (default 15s).

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_minimap.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/perception/minimap.py src/war3_solo_coach/perception/scout.py tests/test_minimap.py
git commit -m "feat: add minimap watcher and auto-scout viewport trigger"
```

---

### Task 6: Match State Tracker & Tier 1 Reflex Rule Engine

**Files:**
- Create: `src/war3_solo_coach/state/tracker.py`
- Create: `src/war3_solo_coach/brain/__init__.py`
- Create: `src/war3_solo_coach/brain/reflex.py`
- Test: `tests/test_reflex.py`

**Step 1: Write the failing test**

`tests/test_reflex.py`:
```python
from pathlib import Path
from war3_solo_coach.brain.reflex import ReflexEngine
from war3_solo_coach.state.models import AlertPriority, GameState, HeroState, MinimapEvent, UpkeepLevel
from war3_solo_coach.state.playbook import load_playbook


def test_reflex_fires_supply_upkeep_floating_gold_and_danger():
    pb = load_playbook(Path("playbooks/undead.yaml"))
    engine = ReflexEngine(pb)

    state = GameState(
        in_game=True,
        elapsed_seconds=300.0,
        gold=620,
        lumber=200,
        food_used=38,
        food_max=40,
        upkeep=UpkeepLevel.NONE,
        floating_gold_seconds=15.0,
        heroes=[HeroState(slot=1, hp_pct=0.20, mana_pct=0.5, alive=True)],
        minimap_events=[MinimapEvent(kind="attack_ping", quadrant="main")],
    )
    alerts = engine.evaluate(state, now=100.0)
    ids = {a.rule_id for a in alerts}
    assert "supply_guard" in ids
    assert "floating_gold" in ids
    assert "hero_low_hp" in ids
    assert "base_under_attack" in ids
    assert any(a.priority == AlertPriority.CRITICAL for a in alerts)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_reflex.py -v`
Expected: FAIL

**Step 3: Implement `tracker.py` and `reflex.py`**

- `MatchTracker`: manages `match_start_ts`, computes `elapsed_seconds`, resets cleanly when `in_game` stays `False` for >10s, accumulates `floating_gold_seconds` while `gold >= threshold` (500 early/mid, 750 late).
- `ReflexEngine`: evaluates Supply Guard (`food_max - food_used <= 3` and `food_max < 50`), Upkeep Guard (`48 <= food_used <= 50`), Floating Gold (`floating_gold_seconds >= 12`), Base Attack (`attack_ping` or `enemy_blip` in `main`), Hero Low HP (`hp_pct < 0.25`), and Playbook checkpoints (firing each checkpoint once per match).

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_reflex.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/state/tracker.py src/war3_solo_coach/brain/__init__.py src/war3_solo_coach/brain/reflex.py tests/test_reflex.py
git commit -m "feat: add match tracker and Tier 1 reflex rule engine"
```

---

### Task 7: Tier 2 Pluggable VLM Strategist & Rolling Match Memory

**Files:**
- Create: `src/war3_solo_coach/brain/strategist.py`
- Test: `tests/test_strategist.py`

**Step 1: Write the failing test**

`tests/test_strategist.py`:
```python
from pathlib import Path
import httpx
import numpy as np
import pytest
import respx

from war3_solo_coach.brain.strategist import StrategistClient
from war3_solo_coach.config import VLMConfig
from war3_solo_coach.state.models import GameState, UpkeepLevel
from war3_solo_coach.state.playbook import load_playbook


@pytest.mark.asyncio
async def test_strategist_parses_json_and_updates_memory():
    cfg = VLMConfig(
        base_url="https://api.example.com/v1",
        model="test-vlm",
        api_key="dummy",
    )
    pb = load_playbook(Path("playbooks/undead.yaml"))
    client = StrategistClient(cfg, pb, language="en")

    with respx.mock:
        respx.post("https://api.example.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '```json\n{"speak": true, "priority": "high", "enemy_race": "orc", "text": "Orc early rush likely, add Nerubian Tower and pull Ghouls", "memory_note": "1:50 Orc FS + early Barracks moving out"}\n```'
                            }
                        }
                    ]
                },
            )
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        state = GameState(in_game=True, elapsed_seconds=110.0, gold=250, lumber=120, food_used=20, food_max=30, upkeep=UpkeepLevel.NONE)
        alert = await client.advise(state, frame, trigger_reason="auto_scout", now=110.0)

    assert alert is not None
    assert "nerubian tower" in alert.text_en.lower()
    assert client.detected_enemy_race == "orc"
    assert len(client.memory_notes) == 1
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_strategist.py -v`
Expected: FAIL

**Step 3: Implement `src/war3_solo_coach/brain/strategist.py`**

Implement:
- Encodes resized JPEG (`jpeg_max_width`, `jpeg_quality`) as base64 data URI.
- Builds concise system + user messages with active playbook summary, matchup-specific threat checklist (`playbook.matchup_hint(enemy_race)`), structured `GameState`, `trigger_reason` (`"auto_scout" | "periodic" | "scout_hotkey" | "ptt"`), rolling last 5 `memory_notes`, language requirement (`en` or `zh`), and `<= 12 words` brevity rule.
- Calls `{base_url}/chat/completions` via `httpx.AsyncClient` with `timeout_seconds` and safe error handling (returns `None` on timeout/HTTP/parse error without raising).
- Strips markdown JSON fences and validates into `StrategistOutput` (`speak`, `priority`, `text`, `enemy_race`, `memory_note`), locking `detected_enemy_race` once identified.

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_strategist.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/brain/strategist.py tests/test_strategist.py
git commit -m "feat: add pluggable VLM strategist with rolling scouting memory"
```

---

### Task 8: Speech Priority Queue, Bilingual TTS & PTT STT Adapters

**Files:**
- Create: `src/war3_solo_coach/voice/__init__.py`
- Create: `src/war3_solo_coach/voice/queue.py`
- Create: `src/war3_solo_coach/voice/tts.py`
- Create: `src/war3_solo_coach/voice/stt.py`
- Test: `tests/test_voice_queue.py`

**Step 1: Write the failing test**

`tests/test_voice_queue.py`:
```python
from war3_solo_coach.state.models import AlertPriority, VoiceAlert
from war3_solo_coach.voice.queue import SpeechQueue


def test_speech_queue_prioritizes_deduplicates_and_drops_expired():
    q = SpeechQueue(ttl_seconds=4.0)
    a_macro = VoiceAlert(rule_id="supply", priority=AlertPriority.MACRO, text_en="Build Ziggurat", text_zh="补通灵塔", created_at=10.0, cooldown_seconds=15.0)
    a_crit = VoiceAlert(rule_id="attack", priority=AlertPriority.CRITICAL, text_en="Base under attack", text_zh="主矿遇袭", created_at=10.5, cooldown_seconds=8.0)
    a_dup = VoiceAlert(rule_id="supply", priority=AlertPriority.MACRO, text_en="Build Ziggurat", text_zh="补通灵塔", created_at=12.0, cooldown_seconds=15.0)

    assert q.enqueue(a_macro, now=10.0) is True
    assert q.enqueue(a_crit, now=10.5) is True
    assert q.enqueue(a_dup, now=12.0) is False  # suppressed by cooldown

    first = q.pop_next(now=11.0)
    assert first is not None and first.rule_id == "attack"

    # Expired after TTL (10.0 + 4.0 < 15.0)
    assert q.pop_next(now=15.0) is None
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_voice_queue.py -v`
Expected: FAIL

**Step 3: Implement `queue.py`, `tts.py`, and `stt.py`**

- `SpeechQueue`: heap-backed priority queue enforcing per-`rule_id` cooldowns and 4s TTL expiration.
- `TTSBackend`: `EdgeTTSBackend` with local WAV/MP3 cache (`cache/voices/{lang}/{hash}.mp3`) + playback via `sounddevice`/`soundfile` (or Windows `winsound`/fallback), `Pyttsx3Backend` offline Windows SAPI fallback, and `ConsoleTTSBackend` for headless testing.
- `STTClient`: records push-to-talk PCM audio via `sounddevice` into in-memory WAV and transcribes via configured OpenAI-compatible `/audio/transcriptions` endpoint.

**Step 4: Run test & commit**

Run: `uv run pytest tests/test_voice_queue.py -v`
Expected: PASS

```bash
git add src/war3_solo_coach/voice/ tests/test_voice_queue.py
git commit -m "feat: add priority speech queue, cached bilingual TTS, and PTT STT"
```

---

### Task 9: Windows Screen Capture, Global Hotkeys, Orchestrator & Replay Pipeline

**Files:**
- Create: `src/war3_solo_coach/capture/screen.py`
- Create: `src/war3_solo_coach/voice/hotkeys.py`
- Create: `src/war3_solo_coach/app.py`
- Create: `src/war3_solo_coach/cli.py`
- Test: `tests/test_replay_pipeline.py`

**Step 1: Write the failing test**

`tests/test_replay_pipeline.py`:
```python
from pathlib import Path
import cv2
import numpy as np
import pytest

from war3_solo_coach.app import CoachApp
from war3_solo_coach.capture.replay import ImageDirFrameSource
from war3_solo_coach.config import AppConfig
from war3_solo_coach.voice.tts import ConsoleTTSBackend


@pytest.mark.asyncio
async def test_coach_app_runs_offline_replay_end_to_end(tmp_path: Path):
    for idx in range(4):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"{idx:03d}.png"), frame)

    cfg = AppConfig(log_dir=str(tmp_path / "logs"))
    cfg.vlm.enabled = False
    cfg.speech.tts_engine = "console"

    tts = ConsoleTTSBackend()
    app = CoachApp(cfg, frame_source=ImageDirFrameSource(tmp_path), tts=tts)
    summary = await app.run_until_eof()

    assert summary["frames_processed"] == 4
    assert list((tmp_path / "logs").glob("session_*.jsonl"))
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_replay_pipeline.py -v`
Expected: FAIL

**Step 3: Implement `screen.py`, `hotkeys.py`, `app.py`, and `cli.py`**

- `screen.py`: Windows Per-Monitor DPI awareness (`ctypes.windll.user32.SetProcessDpiAwarenessContext`), foreground/matching War3 window bounds via `ctypes` `EnumWindows` / `GetClientRect` + `mss` capture, with graceful fallback on non-Windows OS.
- `hotkeys.py`: `pynput.keyboard.Listener` wiring press/release callbacks for `ptt_hotkey` and `scout_hotkey`.
- `app.py`: Main async event loop coordinating Capture -> Perception -> Smoother -> Tracker -> AutoScoutDetector -> ReflexEngine -> Async Strategist (triggered by auto-scout, periodic timer, `F8` scout hotkey, or `V` PTT) -> SpeechQueue -> TTS, plus structured JSONL session telemetry logging.
- `cli.py`: Subcommands:
  - `war3-solo-coach run --config config.yaml`
  - `war3-solo-coach calibrate --config config.yaml --output calibration_preview.png`
  - `war3-solo-coach replay <video_or_dir> --config config.yaml`
  - `war3-solo-coach cache-voices --config config.yaml`

**Step 4: Run tests & commit**

Run: `uv run pytest -v`
Expected: All tests PASS

```bash
git add src/war3_solo_coach/capture/screen.py src/war3_solo_coach/voice/hotkeys.py src/war3_solo_coach/app.py src/war3_solo_coach/cli.py tests/test_replay_pipeline.py
git commit -m "feat: add Windows screen capture, hotkeys, orchestrator, and CLI"
```

---

### Task 10: Windows Packaging Script, CLI Smoke Tests & User Guide

**Files:**
- Create: `scripts/build_windows.py`
- Create: `README.md`
- Test: `tests/test_cli.py`

**Step 1: Write CLI smoke test**

`tests/test_cli.py`:
```python
from pathlib import Path
import cv2
import numpy as np

from war3_solo_coach.cli import run_calibrate_on_image


def test_calibrate_draws_preview_image(tmp_path: Path):
    src = tmp_path / "sample.png"
    out = tmp_path / "preview.png"
    cv2.imwrite(str(src), np.zeros((1080, 1920, 3), dtype=np.uint8))

    run_calibrate_on_image(src, Path("profiles/classic_16x9.yaml"), out)
    assert out.exists()
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL

**Step 3: Implement helper, `scripts/build_windows.py`, and `README.md`**

- Add `run_calibrate_on_image` to `cli.py`.
- Add `scripts/build_windows.py` invoking PyInstaller (`--onedir --name war3-solo-coach`, bundling `profiles/` and `playbooks/`).
- Write concise `README.md` covering Windows setup (`uv run war3-solo-coach`), Borderless/Windowed War3 settings, Ally Color Mode tip, 1-minute calibration, API key / Ollama setup, and PyInstaller `.exe` build instructions.

**Step 4: Run full test suite & commit**

Run: `uv run pytest -v`
Expected: All unit & integration tests PASS with zero errors.

```bash
git add src/war3_solo_coach/cli.py scripts/build_windows.py README.md tests/test_cli.py
git commit -m "feat: add calibration helper, Windows PyInstaller build script, and README"
```
