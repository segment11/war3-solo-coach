# Player-to-Coach Quick-Response Contract (`a / s / d / 5 / 6 / 7` Double-Tap)

**Version:** 1.0  
**Scope:** Real-time Warcraft III 1v1 Voice Coach (`war3-solo-coach` & compatible agents)  
**Design Principle:** Zero voice required, 0ms STT latency, single-hand muscle memory, silence is always safe.

---

## 1. Purpose

During a 200+ APM 1v1 match, players cannot pause to type or hold long voice conversations. This contract defines **6 standardized double-tap keyboard signals (`a`, `s`, `d`, `5`, `6`, `7`)** that allow the player to:
1. Answer proactive binary/multiple-choice coach questions in `< 0.3s`.
2. Push high-value scouting intelligence (e.g., *"Orc is rushing"*, *"Enemy is fast-teching"*, *"Enemy expanded"*) directly into the coach's live state.
3. Request an instant screen inspection or next-step recommendation, or silence a noisy alert.

---

## 2. The 6 Double-Tap Signals

All 6 signals share one consistent two-row layout:
- **Number row (`5`, `6`, `7`)**: **Opponent Intel** (when idle) / **Answer A · B · C** (when coach just asked a question).
- **Home row (`a`, `s`, `d`)**: **Coach Control & On-Demand Analysis** (mnemonic: **A**nalyze screen · **S**trategy now · **D**ismiss/mute).

| Key (Double-Tap) | Signal ID | Mode: `IDLE` (Proactive Player → Coach) | Mode: `AWAITING_ANSWER` (8s window after Coach Question) | Audio Confirmation (`<20ms` cached) |
|---|---|---|---|---|
| **`5 × 2`** | `QR_5` | Set `opponent_posture = fast_tech` | **Yes / Option A** | EN: *"Got it, tech."* / ZH: 「收到，科技」 |
| **`6 × 2`** | `QR_6` | Set `opponent_posture = early_pressure` | **No / Option B** | EN: *"Got it, rush."* / ZH: 「收到，压制」 |
| **`7 × 2`** | `QR_7` | Set `opponent_posture = fast_expand` | **Option C / Unsure (use default)** | EN: *"Got it, expo."* / ZH: 「收到，开矿」 |
| **`a × 2`** | `QR_A` | **Analyze Screen Now** (`scout_snapshot`) — grab viewport immediately & run Tier 2 VLM counter/identification | Same: capture screen to answer visually (cancels pending text question) | Soft *ping* chime |
| **`s × 2`** | `QR_S` | **Strategy / Next-Step Now** (`ask_strategy`) — force immediate Tier 2 advice on tech, resources, or creep route | Repeat / clarify last coach advice briefly | Soft *double-ping* chime |
| **`d × 2`** | `QR_D` | **Dismiss / Mute Topic** (`dismiss_mute`) — mark last alert handled & suppress that rule/topic for `90s` | Cancel pending question silently | Soft *low blip* |

*(Optional companion channel: Push-to-Talk voice hotkey `Mouse4` / `v` remains available for freeform spoken questions outside these 6 fast signals.)*

---

## 3. Interaction State Machine

```text
          ┌──────────────────────────────┐
          │             IDLE             │
          │  5x2 -> posture = fast_tech  │
          │  6x2 -> posture = pressure   │
          │  7x2 -> posture = fast_expo  │
          │  ax2 -> analyze viewport now │
          │  sx2 -> ask next step now    │
          │  dx2 -> mute last alert 90s  │
          └──────────────┬───────────────┘
                         │ Coach asks a question (<=15 ZH chars / <=12 EN words, states default)
                         ▼
          ┌──────────────────────────────┐
          │       AWAITING_ANSWER        │  (Active window: 8.0 seconds)
          │  5x2 -> Answer A / Yes       │
          │  6x2 -> Answer B / No        │
          │  7x2 -> Answer C / Default   │
          │  ax2 -> Visual answer (VLM)  │
          │  sx2 -> Repeat / clarify     │
          │  dx2 -> Cancel question      │
          │  8s timeout -> Apply default │
          └──────────────┬───────────────┘
                         │ Resolved / Timed out / Cancelled
                         ▼
                       IDLE
```

### Mandatory Rules for Coach Questions
Whenever the coach enters `AWAITING_ANSWER`, the spoken prompt MUST:
1. Map cleanly to `5` (Yes / A) and `6` (No / B) — and optionally `7` (C / Unsure).
2. State the fallback default explicitly (e.g., *"对面科技还是压制？不回按稳健打"*).
3. Never nag or repeat if the 8-second window expires with no input.

---

## 4. Detection & Anti-Misfire Rules

Because `a` (Attack-Move), `s` (Stop), `d` (abilities), and `5–7` (control groups) are also valid Warcraft III keys, the detector MUST enforce strict filtering to minimize accidental triggers during micro:

| Parameter | Default | Rule |
|---|---|---|
| `double_tap_min_ms` | `40` | Ignore key-repeat / hardware bounce faster than `40ms`. |
| `double_tap_max_ms` | `260` | Both key-down events must occur within `260ms`, with **no other key pressed in between**. |
| `triple_tap_reject` | `true` | If a 3rd tap of the same key arrives within `220ms` (typical spam-clicking `a`/`s`/`5` during micro), cancel/ignore the signal (add a tiny `120ms` confirmation settle delay for `a`/`s`/`d` so 3+ rapid micro taps don't fire). |
| `ignore_with_modifiers` | `true` | Ignore whenever `Ctrl`, `Shift`, or `Alt` is held (protects `Ctrl+5/6/7` control-group binding and `Shift+A` queued attacks). |
| `foreground_only` | `true` | Only active when the Warcraft III game window is in the foreground. |
| `chat_pause` | `true` | Pause signal detection after pressing `Enter` (in-game chat open) until the next `Enter` or `Esc`. |
| `per_signal_cooldown_ms` | `2000` | Prevent duplicate firing within `2.0s` of a confirmed signal. |

> **Player Tip:** If your muscle memory spams `a` or `s` twice quickly in combat, you can either tighten `double_tap_max_ms` (e.g., `200ms`) or remap any individual slot in `config.yaml` without changing the signal IDs (`QR_5`, `QR_6`, `QR_7`, `QR_A`, `QR_S`, `QR_D`).

---

## 5. Standard Event Payload & Config Schema

### Event Schema (Internal & SQLite Session Log)

```json
{
  "event_type": "quick_response",
  "signal_id": "QR_5",
  "key": "5",
  "mode": "idle",
  "semantic_action": "set_posture_fast_tech",
  "question_id": null,
  "match_elapsed_s": 168.4,
  "timestamp_utc": "2026-12-07T04:28:00Z"
}
```

### Configuration Block (`config.yaml`)

```yaml
quick_response:
  enabled: true
  double_tap_min_ms: 40
  double_tap_max_ms: 260
  micro_spam_settle_ms: 120     # rejects 3+ rapid taps on a/s/d
  question_window_seconds: 8.0
  mute_duration_seconds: 90.0
  per_signal_cooldown_ms: 2000
  ignore_with_modifiers: true
  foreground_only: true
  chat_pause: true
  bindings:
    QR_5: "5"
    QR_6: "6"
    QR_7: "7"
    QR_A: "a"
    QR_S: "s"
    QR_D: "d"
```

---

## 6. How Each Signal Updates Coach State

- **`QR_5` (`fast_tech`)**: Sets `GameState.opponent_posture = "fast_tech"`, appends `"Player confirmed opponent fast-teching"` to `memory_notes`, switches active playbook to the greedy-tech branch (e.g., allows holding 3 Moon Wells / delaying Shop to T3 without Supply Guard nagging).
- **`QR_6` (`early_pressure`)**: Sets `GameState.opponent_posture = "early_pressure"`, appends `"Player confirmed early pressure / rush"`, activates defensive branch (early Shop, tower check, extra units, suppresses greedy tech prompts).
- **`QR_7` (`fast_expand`)**: Sets `GameState.opponent_posture = "fast_expand"`, appends `"Player confirmed opponent expanding"`, activates punish-or-match-expo guidance.
- **`QR_A` (`scout_snapshot`)**: Immediately captures a viewport JPEG (`~768px`), bypasses periodic timer cooldown, dispatches Tier 2 VLM with `trigger_reason = "quick_scout"`, and cancels any open question.
- **`QR_S` (`ask_strategy`)**: Dispatches Tier 2 VLM with `trigger_reason = "quick_strategy"` (current HUD + resource curve delta + active creep/posture state) for a 1-sentence next-step call.
- **`QR_D` (`dismiss_mute`)**: Marks the most recent `VoiceAlert.rule_id` as acknowledged/muted for `90s` (logged to SQLite so post-game tuning sees which alerts players dismiss frequently).
