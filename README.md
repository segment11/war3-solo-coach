# war3-solo-coach

Real-time, **screen-only** AI voice coach for Warcraft III 1v1 practice and sparring.

---

## 1. Overview & Design Principles

`war3-solo-coach` watches your Warcraft III game window like a human coach sitting behind your shoulder and speaks concise, actionable callouts.

- **Strictly Screen-Only (Fair-Play Safe):** Zero memory reading, zero packet sniffing, and zero keyboard/mouse injection.
- **Two-Tier Real-Time Architecture:**
  - **Tier 1 — Local CV / Reflex Engine (`<15 ms`):** Reads HUD resources, supply, game clock, minimap activity, and playbook timing checkpoints locally with OpenCV + `mss`.
  - **Tier 2 — Pluggable VLM Strategist + SQLite Memory:** Periodically or on-demand sends a downscaled viewport snapshot + live game state to an OpenAI-compatible VLM (e.g. Gemini Flash) or local Ollama model, backed by a per-match SQLite session log (`data/coach.db`).
- **Zero-STT Quick-Response (`a / s / d / 5 / 6 / 7`):** Answer coach questions or report opponent posture in `<0.3 s` with single-hand double-tap muscle memory and `<20 ms` cached audio confirmation.

---

## 2. Windows 10/11 Quickstart (`uv`)

### Prerequisites
- Windows 10 or Windows 11 (64-bit)
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)

### Install & Configure

```powershell
# 1. Install runtime dependencies
uv sync

# 2. Create your local config from the example template
Copy-Item config.example.yaml config.yaml
```

Choose your Tier 2 VLM provider:

- **Option A — Cloud OpenAI-Compatible API (default: Gemini Flash):**
  ```powershell
  $env:WAR3_SOLO_COACH_API_KEY = "your-api-key-here"
  ```
- **Option B — Zhipu GLM-5.4 / MiniMax-M4 (Low-Latency Coaching Presets):**
  Use `extra_body` to disable or lower reasoning overhead for fast real-time responses (~3–7s; `timeout_seconds: 12.0` gives safe headroom when `external_references` is enabled):
  ```yaml
  # Zhipu GLM-5.4 Coding Plan (set $env:ZHIPU_API_KEY = "...")
  # Note: standard pay-as-you-go Zhipu keys use https://open.bigmodel.cn/api/paas/v4
  vlm:
    enabled: true
    provider: openai_compat
    base_url: https://open.bigmodel.cn/api/coding/paas/v4
    model: glm-5.4              # or glm-5.3-flash for fastest callouts
    api_key_env: ZHIPU_API_KEY
    timeout_seconds: 12.0
    extra_body:
      thinking:
        type: disabled
  ```
  ```yaml
  # MiniMax-M4 (set $env:MINIMAX_API_KEY = "...")
  vlm:
    enabled: true
    provider: openai_compat
    base_url: https://api.minimaxi.com/v1
    model: MiniMax-M4           # or MiniMax-M3.1-Flash
    api_key_env: MINIMAX_API_KEY
    timeout_seconds: 12.0
    extra_body:
      reasoning_effort: low
  ```
  *Tip: Coding-plan endpoints do not expose Whisper `/audio/transcriptions`. If you use Push-to-Talk (`V`), configure a separate Whisper-compatible `speech.stt_base_url` (and `speech.stt_api_key_env`); Quick-Response (`a/s/d/5/6/7`) and `F8` Scout work without STT.*
- **Option C — Keyless Local Ollama:**
  Edit `config.yaml` under `vlm:`:
  ```yaml
  vlm:
    enabled: true
    provider: ollama
    base_url: http://localhost:11434/v1
    model: qwen2.5vl:7b
  ```
- **Option D — 100% Offline Local Reflex Only:**
  Pass `--no-vlm` when running `war3-solo-coach run` (or set `vlm.enabled: false` in `config.yaml`).

### Dynamic External References (`external_references`, Optional)
Point `external_references` in `config.yaml` at external Markdown knowledge/tactics files (for example, a sibling `war3-replays-coach` repository) to enrich the Tier 2 VLM strategist prompt without duplicating files:

```yaml
external_references:
  - path: ../war3-replays-coach/reference/tactics.md
    include_sections: ["通用骨架", "对人族", "对兽族", "对不死", "内战", "被 TR 怎么打", "雇佣兵"]
    exclude_sections: ["待验证"]
    max_chars: 4000
    matchup_aware: true
  - path: ../war3-replays-coach/reference/knowledge.md
    include_sections: ["暗夜门槛速查", "人口与维护费", "暗夜可复用规则", "对手种族专项"]
    max_chars: 3200
    matchup_aware: true
```

- **Automatic `mtime` Hot-Reload:** Each file is cached by `(mtime_ns, size)` so unchanged files incur zero extra file reads, while edits on disk take effect immediately on the next strategist turn. Missing or unreadable files log a single warning and are skipped gracefully.
- **Safe Section Filtering:** `## [review]` and `## [meta]` sections (and their `###` children) are always skipped, fenced code blocks are ignored for heading detection, `include_sections` matches parent `##` sections (with children, deduplicated) or standalone `###` subsections, `exclude_sections` removes matching headings, and `max_chars` caps each reference cleanly.
- **Matchup-Aware Pruning:** When `matchup_aware: true` and the opponent's race is detected (`human`, `orc`, `undead`, `night_elf`), general sections + the active matchup are kept while the other three race-specific sections are pruned to save prompt tokens.

---

## 3. Warcraft III Setup (Required for Screen Capture)

1. **Display Mode:** Run Warcraft III in **Borderless Fullscreen** or **Windowed** mode (for Classic 1.26–1.28, add `-window` to your game shortcut). Exclusive fullscreen blocks desktop frame capture.
2. **Ally Color Mode:** Press **`Alt+A`** in-game so your units/minimap appear in **teal/cyan** and enemy units appear in **red**.
3. **HUD Profile & Patch:** Set `profile:` and `patch:` in `config.yaml` to match your game client:
   - `patch: "1.27"` (default — KK Platform Classic 1.27 rules: 37.5 lumber/min Wisps, 425g 2nd hero, `Reht` Hippogryph Taming, 1,096-game 1.27 NE tactics) or `patch: "2.0+"` (Reforged / W3Champions; also overridable via `--patch 1.27|2.0+`).
   - `profiles/classic_16x9.yaml` (Classic widescreen 16:9)
   - `profiles/classic_4x3.yaml` (Classic 4:3)
   - `profiles/reforged_16x9.yaml` (Warcraft III: Reforged 16:9)
4. **Windows Administrator / UIPI Note:** Windows UI Privilege Isolation (UIPI) prevents a standard-privilege process from receiving global hotkeys or capturing windows owned by an elevated process. If you run Warcraft III as Administrator, launch PowerShell / `war3-solo-coach` as Administrator as well.

---

## 4. 1-Minute Calibration & Voice Caching

### Step 1: Verify HUD ROI Alignment
Grab a live Warcraft III frame and inspect the drawn HUD bounding boxes:

```powershell
uv run war3-solo-coach calibrate --config config.yaml --output calibration_preview.png
```

Or test offline against an existing screenshot:

```powershell
uv run war3-solo-coach calibrate --config config.yaml --image sample.png --output calibration_preview.png
```

Open `calibration_preview.png` and verify that the minimap, gold, lumber, food/supply, and clock boxes align with your HUD.

### Step 2: Pre-Cache Instant Voice Clips
Pre-synthesize Tier 1 alerts, playbook checkpoints, and Quick-Response confirmations so they play in `<20 ms` during a match:

```powershell
uv run war3-solo-coach cache-voices --config config.yaml
```

By default this uses `edge-tts` neural voices (`en-US-AriaNeural` / `zh-CN-XiaoxiaoNeural`) and falls back automatically to offline Windows SAPI (`pyttsx3`) when offline.

---

## 5. Running Live & Offline Replay Mode

### Live Coaching
By default, `--map` is **optional**: omitting it enables **automatic per-match map detection** across all 11 KK Platform 1.27 1v1 maps in `maps/` (`Amazonia`, `AutumnLeaves`, `ConcealedHill`, `EchoIsles`, `Hammerfall`, `LastRefuge`, `NorthernIsles`, `TerenasStandLV`, `Tidehunters`, `TurtleRock`, `TwistedMeadows`). When a new ladder match starts (or after `F9` reset), the coach identifies the map automatically from early-game minimap creep camp dots and logs it to SQLite.

```powershell
uv run war3-solo-coach run --config config.yaml
```

To pin a specific map profile instead of auto-detecting:

```powershell
uv run war3-solo-coach run --config config.yaml --map maps/last_refuge.yaml
```

For 100% offline local reflex coaching (no VLM network calls):

```powershell
uv run war3-solo-coach run --config config.yaml --no-vlm
```

### Generate a Pixel-Exact Map Profile From a Screenshot
Add or fine-tune any custom/ladder map directly from a Warcraft III opening screenshot (extracting exact green/orange/red minimap camp coordinates and an optional verification preview):

```powershell
uv run war3-solo-coach map-from-image screenshot.png --name CustomMap --output maps/custom_map.yaml --profile profiles/classic_16x9.yaml --preview custom_map_preview.png
```

### Offline Replay Tuning (Video or Screenshot Directory)
Run the full CV + reflex pipeline against a recorded `.mp4`/`.mkv` match or a folder of screenshots:

```powershell
uv run war3-solo-coach replay <video_or_dir> --config config.yaml --no-vlm --tts console
```

### `.w3g` Replay Corpus Analysis (Classic & Reforged)
Mine a folder of Classic (1.26–1.28) or Reforged (1.32–2.0) `.w3g` replays to generate a matchup report and draft race playbook:

```powershell
uv run war3-solo-coach analyze-replays replays/ --race night_elf
```

---

## 6. Quick-Response Hotkey Cheat Sheet

Double-tap keys within `40–260 ms` (no modifiers held; automatically paused while in-game chat is open). See the full specification in [`docs/contracts/quick-response-contract.md`](docs/contracts/quick-response-contract.md).

| Hotkey | Signal | `AWAITING_ANSWER` (8s window after Coach Question) | `IDLE` (Proactive Player → Coach) |
|---|---|---|---|
| **`5 × 2`** | `QR_5` | **Yes / Option A** | Opponent is **fast-teching** (`fast_tech`) |
| **`6 × 2`** | `QR_6` | **No / Option B** | Opponent is **rushing / early pressure** (`early_pressure`) |
| **`7 × 2`** | `QR_7` | **Option C / Unsure (use default)** | Opponent is **fast-expanding** (`fast_expand`) |
| **`a × 2`** | `QR_A` | Capture screen to answer visually (cancels question) | **Analyze Screen Now** — immediate Tier 2 VLM scout snapshot |
| **`s × 2`** | `QR_S` | Repeat / clarify last coach advice | **Strategy / Next-Step Now** — immediate Tier 2 advice |
| **`d × 2`** | `QR_D` | Cancel pending question silently | **Dismiss / Mute Topic** — silence last alert rule for `90s` |
| **`V` (hold)** | PTT | Push-to-Talk freeform voice question | Push-to-Talk freeform voice question |
| **`F8`** | Scout | Manual scout snapshot | Manual scout snapshot |
| **`F9`** | Reset | Manual match reset (closes session & resets clock/state) | Manual match reset (closes session & resets clock/state) |
| **`Pause`** | Pause | Manual pause/resume toggle (alongside automatic visual freeze detection) | Manual pause/resume toggle (alongside automatic visual freeze detection) |

---

## 7. Building a Standalone Windows `.exe`

Package `war3-solo-coach` and all runtime assets (`profiles/`, `maps/`, `playbooks/`, `knowledge/`, `config.example.yaml`) into a standalone Windows `--onedir` bundle with PyInstaller:

```powershell
# 1. Install PyInstaller build extra
uv sync --extra windows-build

# 2. Preview the exact PyInstaller command (optional)
uv run python scripts/build_windows.py --dry-run

# 3. Build dist\war3-solo-coach\war3-solo-coach.exe
uv run python scripts/build_windows.py
```

`build_windows.py` copies `config.example.yaml` into `dist\war3-solo-coach\` alongside `war3-solo-coach.exe` so you can copy it to `config.yaml` and run the executable directly without installing Python. Pass `--onefile` if you prefer a single-file binary.

---

## 8. Repository Structure

```text
war3-solo-coach/
├── config.example.yaml          # Starter configuration (EN/ZH, VLM, TTS, hotkeys)
├── knowledge/
│   └── war3-solo-coach.md       # Patch 2.0.3+ empirical 1v1 coaching knowledge base
├── playbooks/                   # Race timing checkpoints & posture rules (NE, UD)
├── profiles/                    # Normalized HUD ROI profiles (Classic 16:9/4:3, Reforged 16:9)
├── maps/                        # 11 KK Platform 1.27 1v1 map creep camp profiles (auto-detected)
├── reports/                     # Empirical replay corpus reports (NE, UD)
├── docs/
│   ├── contracts/               # Quick-Response double-tap contract (a/s/d/5/6/7)
│   └── plans/                   # Architecture & implementation plans
├── scripts/
│   ├── build_windows.py         # PyInstaller Windows bundle builder
│   └── pyinstaller_entry.py     # Frozen CLI entrypoint
├── src/war3_solo_coach/
│   ├── app.py                   # Async CoachApp orchestrator
│   ├── cli.py                   # CLI (run, replay, calibrate, map-from-image, cache-voices, analyze-replays)
│   ├── capture/                 # Windows DPI-aware screen capture + offline replay sources
│   ├── perception/              # Tier 1 CV (digits, HUD, minimap, map_detector, activity, pause, smoother)
│   ├── state/                   # Models, SQLite WAL session store, MatchTracker, playbooks
│   ├── brain/                   # Tier 1 ReflexEngine + Tier 2 VLM StrategistClient
│   ├── voice/                   # Quick-Response, priority SpeechQueue, TTS, PTT/STT, hotkeys
│   └── replays/                 # Pure-Python Classic + Reforged .w3g parser & corpus miner
└── tests/                       # Cross-platform unit & integration test suite
```

---

## 9. Development & Testing

All unit and integration tests run cross-platform on **Linux and Windows** without requiring Warcraft III, a microphone, or live API keys:

```bash
uv sync --extra dev
uv run pytest -v -W error
```
