# Warcraft III 1v1 Real-Time AI Voice Coach — Design Document

**Date:** 2026-12-07  
**Status:** Validated  
**Target Platform:** Windows 10/11 (Warcraft III Classic 1.26–1.28 & Reforged; core logic & test suite cross-platform on Linux/Windows)

---

## 1. Purpose & Scope

Build a **real-time, screen-only AI Voice Coach** for Warcraft III 1v1 practice and sparring. Rather than automating keyboard/mouse inputs or reading game memory/network packets, the coach observes only what is already visible on the player's screen and delivers short, timely voice callouts through the player's headset while the human retains full control of gameplay.

### Key Goals
- **Phase 0 — Replay-Driven Knowledge Extraction (Classic 1.26–1.28 `.w3g`)**: Parse a local corpus of Classic 1v1 `.w3g` replays to empirically mine exact build-order timings (p25/median/p75), opponent rush/cheese signatures (e.g., Orc BM harass, FS+HH pressure, Tower Rush, Human Fast Expo), and winning Undead responses—producing a human-readable report for joint review before locking in live checklists.
- **Proactive Macro & Timing Alerts**: Supply blocks, upkeep threshold warnings, floating gold, minimap under-attack alerts, hero low-HP warnings, and data-backed build-order milestones.
- **On-Demand Strategic Advice**: Auto-Scout viewport triggers, periodic multimodal LLM check-ins, instant Scout Snapshot analysis (`F8`), and Push-to-Talk (`V`) voice Q&A.
- **Race Scope**: Launch with **Undead 1v1** meta playbooks (DK + Lich + Fiends/Statues/Destroyers), architected with data-driven YAML playbooks so Human, Orc, and Night Elf drop in cleanly later.
- **Bilingual**: Configurable **English** and **Chinese (中文)** callouts, prompts, and speech recognition.
- **Fair-Play & Practice Scope**: Strictly screen-only perception (no memory reading, no packet sniffing, no input injection). Intended for local practice, sparring, and replay review—respecting competitive platform/tournament rules regarding live coaching.
- **Easy Windows Deployment**: Pure pre-built Python wheels (`uv` / `venv`) plus an optional standalone PyInstaller `.exe` bundle.

### Delivery Roadmap
1. **Phase 0 (Build First)**: Pure-Python Classic 1.26–1.28 `.w3g` parser + batch corpus miner + Markdown/YAML report generator (`war3-solo-coach analyze-replays <dir>`).
2. **Joint Checklist Review Checkpoint**: Analyze the user's replay corpus, inspect `reports/undead_replay_report.md` together, debate matchup threats/triggers, and finalize `playbooks/undead.yaml`.
3. **Phase 1 (Live Voice Coach)**: Build and verify the screen-only Two-Tier Real-Time Voice Coach using the finalized checklists.

---

## 2. System Architecture & Data Flow

We use a **Two-Tier Hybrid Architecture** that separates sub-50ms deterministic HUD reflexes from higher-latency multimodal strategic reasoning.

```text
                  [War3 Window (Screen Only)]
                              │
                    Capture Loop (1–2 Hz)
                              │
             ┌────────────────┴────────────────┐
             ▼                                 ▼
   [Tier 1: Local HUD & Minimap CV]    [Viewport Snapshot Buffer]
   • Gold, Lumber, Food, Upkeep        • Resized JPEG (~768px)
   • Hero count, HP/Mana bars          • Sent every 25–30s, on Scout
   • Minimap enemy blip / ping           hotkey, or on PTT question
             │                                 │
             ▼                                 │
   [Match State Tracker] ──────────────────────┤
   • Game clock, phase (Early/Mid/Late)        │
   • Anti-flicker smoothing & trends           │
   • Active Race Playbook (Undead YAML)        │
             │                                 ▼
             ▼                       [Tier 2: VLM Strategist]
   [Reflex Rule Engine]              • OpenAI-compat / Gemini / Ollama
   • Instant macro/timing alerts     • Rolling 5-item scouting memory
   • Cooldowns & de-duplication      • Strict JSON (<=12 words)
             │                                 │
             └──────────────┬──────────────────┘
                            ▼
                 [Speech Manager (Priority Queue)]
                 • Drops stale alerts (4s TTL)
                 • Cached reflex WAVs (<20ms) + dynamic TTS
                 • Push-to-Talk STT (EN / ZH)
                            │
                            ▼
                     [Headset Audio]
```

### Package Layout

```text
war3_solo_coach/
├── pyproject.toml
├── config.example.yaml
├── profiles/
│   ├── classic_16x9.yaml
│   ├── classic_4x3.yaml
│   └── reforged_16x9.yaml
├── playbooks/
│   └── undead.yaml
├── src/war3_solo_coach/
│   ├── __init__.py
│   ├── config.py             # Pydantic config loader & validation
│   ├── cli.py                # CLI entry: analyze-replays, run, calibrate, replay, cache-voices
│   ├── replays/              # Phase 0: Classic 1.26-1.28 .w3g analyzer & checklist miner
│   │   ├── objects.py        # 4-char War3 object ID registry (all 4 races: units/buildings/heroes/items)
│   │   ├── parser.py         # Pure-Python Classic .w3g binary/zlib action-stream parser
│   │   ├── miner.py          # Matchup grouping, opening/rush classifier, p25/median/p75 timing stats
│   │   └── report.py         # Markdown matchup report & draft YAML playbook exporter
│   ├── capture/
│   │   ├── base.py           # FrameSource protocol & ROI cropper
│   │   ├── screen.py         # Windows mss capture + DPI awareness + window locator
│   │   └── replay.py         # Offline video / image folder FrameSource
│   ├── perception/
│   │   ├── digits.py         # Connected-component glyph template digit reader
│   │   ├── hud.py            # Gold, lumber, food, upkeep, hero bars, in-game detector
│   │   ├── minimap.py        # Attack-ping & enemy-color blip detector
│   │   └── smoother.py       # Multi-frame consensus & anti-flicker filter
│   ├── state/
│   │   ├── models.py         # GameState, HeroState, Alert, StrategistOutput
│   │   ├── playbook.py       # YAML race playbook loader & milestone evaluator
│   │   └── tracker.py        # Match clock, phase detection, floating-gold timers
│   ├── brain/
│   │   ├── reflex.py         # Tier 1 deterministic macro/danger rules
│   │   └── strategist.py     # Tier 2 async pluggable VLM client + rolling memory
│   ├── voice/
│   │   ├── queue.py          # Priority queue, cooldowns, TTL expiry
│   │   ├── tts.py            # edge-tts + cached reflex WAVs + pyttsx3 fallback
│   │   ├── stt.py            # Pluggable Whisper/Gemini/local STT
│   │   └── hotkeys.py        # Global PTT & Scout Snapshot hotkeys (pynput)
│   └── app.py                # Main async orchestrator & JSONL session logger
└── tests/
    ├── test_config.py
    ├── test_perception.py
    ├── test_state_and_playbook.py
    ├── test_reflex.py
    ├── test_strategist.py
    ├── test_voice_queue.py
    └── test_replay_pipeline.py
```

---

## 3. Component Design

### 3.0 Phase 0 — Classic 1.26–1.28 `.w3g` Replay Analyzer (`replays/`)
- **Binary Parser (`replays/parser.py`)**: Pure-Python decoder for Classic 1.26a–1.28 `.w3g` files (`Warcraft III recorded game\x1a\0` 68-byte header, `zlib` 8KB blocks, slot records `0x19`, TimeSlot blocks `0x1E`/`0x1F`, and player action streams `0x10` train/tech/item/upgrade, `0x11` build at `(x,y)` and move/attack coordinates, `0x12` target orders, `0x17` leave, `0x68` pings).
- **Object ID Registry (`replays/objects.py`)**: Maps Classic 4-char object codes (`Udea`, `Ulic`, `uaco`, `ugho`, `ucry`, `unp1`, `unp2`, `uzig`, `uzg2`, `Obla`, `Ofar`, `ocgr`, `ohun`, `obar`, `owtw`, `Hamg`, `htow`, `Edem`, `eaoe`, etc.) to structured metadata `(race, category, name)`.
- **Corpus Miner (`replays/miner.py`)**:
  - Filters 1v1 matches, groups by matchup (`UD vs ORC`, `UD vs HU`, `UD vs NE`, `UD vs UD`), and classifies opponent archetypes (e.g., *Orc BM Standard*, *Orc FS+HH Pressure*, *Orc Tower Rush*, *Human Fast Expo*, *NE Huntress/AoW Rush*) using hero picks, building order, and early forward build/move coordinates.
  - Computes empirical **p25 / median / p75** timings for key buildings, tech tiers, hero picks, and rush tells, plus winning Undead counter-timings (e.g., Nerubian Tower timing vs rush vs standard).
- **Report & Draft Exporter (`replays/report.py`)**: Generates `reports/<race>_replay_report.md` for human-in-the-loop discussion and exports `playbooks/<race>.draft.yaml` to be reviewed and promoted into `playbooks/undead.yaml`.

### 3.1 Capture & Calibration (`capture/`)
- **Resolution-Independent Profiles**: Every HUD region (Gold, Lumber, Food, Upkeep, Hero Slots 1–3, Minimap, Viewport) is specified as normalized `(x, y, w, h)` ratios relative to the War3 client area.
- **Windows Ergonomics**:
  - Enable Per-Monitor DPI awareness (`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`) on startup to avoid coordinate drift under 125%/150% Windows scaling.
  - Recommend Borderless / Windowed mode (`-window` in Classic; Windowed Fullscreen in Reforged) for reliable zero-overhead GDI capture.
  - Warn at startup if War3 is running elevated while the coach is not (Windows UIPI blocks cross-privilege global hotkeys).
- **Calibration CLI (`war3-solo-coach calibrate`)**: Captures a frame, draws labeled ROI boxes onto `calibration_preview.png`, and optionally extracts digit templates from the current font.

### 3.2 Perception Layer (`perception/`)
- **Digit Reader**: Thresholds high-contrast War3 HUD text on dark bars, segments connected glyph blobs, and matches against `0–9` and `/` bitmap templates via normalized cross-correlation (<5ms per frame, zero external OCR binaries).
- **HUD Parser**:
  - Reads `gold`, `lumber`, `food_used`, `food_max`, `upkeep` (HSV green/yellow/red), and 1–3 top-left hero portraits (`hp_pct`, `mana_pct`, `alive`).
  - Returns `(value, confidence)` per field; low-confidence reads are ignored rather than corrupting state.
  - Detects active in-game state via HUD anchor checks to auto-start/reset the match clock.
- **Minimap Watcher**:
  - Detects bright flashing under-attack ping rings and enemy-color pixel clusters (works best with War3's built-in Ally Color Mode: Blue ally, Red enemy).
  - Maps alerts to coarse map quadrants (*Main*, *Natural*, *Center*, *Enemy Half*).
- **Auto-Scout Viewport Detector (`perception/scout.py`)**:
  - Scans the main 3D viewport for enemy-colored HP bars / red unit pixels (in Ally Color Mode) and checks for early enemy minimap blips crossing into the player's half before 3:00.
  - Emits an `auto_scout_trigger` event (rate-limited to ~15s cooldown) so Tier 2 VLM immediately inspects what the player just scouted without requiring a keypress.
- **Anti-Flicker Smoother**: Requires 2 consecutive agreeing frames (or 3-frame median) for state transitions, preventing false callouts from tooltips, chat overlays, or alt-tabbing.

### 3.3 Decision Layer (`state/` & `brain/`)
- **Tier 1 — Reflex Rule Engine (`brain/reflex.py`)**:
  - Runs on every tick (1–2 Hz, <5ms) using smoothed `GameState` + `Playbook`:
    - **Supply Guard**: `food_max - food_used <= 3` (below 50 food) -> *"Build Ziggurat"* / *"补通灵塔"*.
    - **Upkeep Guard**: `48 <= food_used <= 50` -> *"Hold 50 food, bank gold"* / *"卡50人口，先攒钱"*.
    - **Floating Gold**: `gold >= 500` (early/mid) or `>= 750` (late) sustained >12s -> *"Spend your gold"* / *"余钱太多，花钱"*.
    - **Danger Alerts**: Minimap attack ping or Hero HP < 25% -> *"Base under attack"* / *"主矿遇袭"*, *"Hero low HP"* / *"英雄残血"*.
    - **Playbook Checkpoints & Matchup Threat Profiles**: Time/food milestones plus per-opponent threat checklists (`matchups.orc`, `matchups.human`, `matchups.night_elf`, `matchups.undead`) loaded from `playbooks/undead.yaml` (e.g., vs Orc: 1:30–3:00 BM harass / FS Headhunter / Tower Rush cues; 4:00–5:30 Raider/SH timing).
- **Tier 2 — Async VLM Strategist (`brain/strategist.py`)**:
  - Pluggable OpenAI-compatible HTTP client (`httpx` / `openai` SDK) supporting Gemini OpenAI-compat endpoint, OpenAI, and local Ollama via `base_url` + `model` + `api_key`.
  - **4 Triggers**:
    1. **Auto-Scout Trigger** (automatic when local CV spots enemy units/HP bars in the viewport or early enemy minimap blips before 3:00, rate-limited by 15s cooldown).
    2. **Periodic timer** (default every 25–30s after 2:00, silent unless actionable).
    3. **One-tap Scout Snapshot hotkey (`F8`)**.
    4. **Push-to-Talk voice question (`V`)**.
  - Sends compact JSON game state + active playbook + matchup-specific checklist (once `enemy_race` is identified from loading screen / first scout) + rolling 5-item `memory_notes` + downscaled viewport JPEG (`~768px` wide, quality 70).
  - Expects strict JSON: `{"speak": bool, "priority": "low|normal|high", "text": "<= 12 words", "enemy_race": "orc|human|night_elf|undead|null", "memory_note": "..."}`. Once `enemy_race` is detected, it is locked into match state for the rest of the game.

### 3.4 Voice & Speech Manager (`voice/`)
- **Priority Queue**: `CRITICAL (4)` > `PTT_ANSWER (3)` > `MACRO (2)` > `STRATEGY (1)`.
- **Anti-Spam**: Per-rule cooldown timers (e.g., 15s for supply/gold, 8s for base attack) and a 4-second TTL that drops stale queued messages before playback.
- **Cached Reflex Audio**: Pre-renders the fixed Tier 1 phrases (EN & ZH) via `edge-tts` into a local `cache/voices/` directory so urgent alerts play in **<20ms** offline. Dynamic VLM replies stream through `edge-tts` with automatic fallback to Windows SAPI (`pyttsx3`).
- **Push-to-Talk STT**: Records microphone audio while hotkey is held (`sounddevice`), transcribes via configured cloud Whisper/Gemini endpoint (or optional local `faster-whisper`), and dispatches immediately to Tier 2.

---

## 4. Error Handling, Budgets & Verification

### Error Handling
- **Window missing / minimized / menu**: Pause coaching cleanly at 0.5 Hz idle poll; never emit alerts outside an active match.
- **API timeout / offline**: 6-second timeout + exponential backoff; Tier 1 local coaching continues unaffected.
- **Invalid LLM JSON**: Strip code fences, validate with Pydantic; drop malformed turns safely and log raw output to `logs/session_<ts>.jsonl`.
- **TTS failure**: Fallback from `edge-tts` -> `pyttsx3` -> console print.

### Resource & Cost Budgets
- **CPU**: <3% average on modern Windows desktop CPUs (no GPU required).
- **Memory**: <150 MB.
- **Token Cost**: ~300 image tokens + ~400 text tokens per VLM call -> ~$0.01–$0.04 per 20-minute match on Flash/mini cloud models ($0 on local Ollama).

### Verification Strategy
- **Unit & Integration Tests (`pytest`)**: Synthetic HUD/minimap images, simulated 15-minute `GameState` timelines, rule/cooldown checks, mocked VLM/TTS/STT adapters—all runnable on Linux or Windows without Warcraft III installed.
- **Offline Replay Harness (`war3-solo-coach replay <video_or_dir>`)**: Feeds recorded match videos or screenshot folders through the exact live pipeline for rapid tuning.
- **Session Telemetry (`logs/session_*.jsonl`)**: Records parsed state snapshots, fired alerts, VLM responses, and latencies for post-match review.
