from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import respx

from war3_solo_coach.brain import ReflexEngine, StrategistClient
from war3_solo_coach.config import QuickResponseConfig, SpeechConfig, VLMConfig
from war3_solo_coach.state import (
    ActivityState,
    AlertPriority,
    GameState,
    HeroState,
    MinimapEvent,
    OpponentPosture,
    SessionStore,
    UpkeepLevel,
    VoiceAlert,
    load_knowledge,
    load_playbook,
)
from war3_solo_coach.state.tracker import MatchTracker
from war3_solo_coach.voice import (
    EdgeTTSBackend,
    MicRecorder,
    QuickResponseController,
    SpeechQueue,
    apply_quick_response,
    create_stt_client,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _chat_completion_json(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-m2-int",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
                "finish_reason": "stop",
            }
        ],
    }


def _make_dummy_frame() -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:, :, 1] = 90
    frame[80:200, 120:320] = (40, 180, 220)
    return frame


@respx.mock
async def test_milestone2_end_to_end_async_pipeline(tmp_path: Path) -> None:
    vlm_base = "https://mock-vlm.local/v1"
    stt_base = "http://mock-whisper.local/v1"

    vlm_cfg = VLMConfig(
        enabled=True,
        base_url=vlm_base,
        model="gemini-2.0-flash",
        api_key="test-vlm-key",
        timeout_seconds=5.0,
    )
    speech_cfg = SpeechConfig(
        tts_engine="edge",
        cache_dir=str(tmp_path / "voice_cache"),
        stt_base_url=stt_base,
        stt_model="whisper-1",
    )
    qr_cfg = QuickResponseConfig()

    playbook = load_playbook(REPO_ROOT / "playbooks/night_elf.yaml")
    knowledge = load_knowledge(REPO_ROOT / "knowledge/war3-solo-coach.md")

    tracker = MatchTracker(player_race="night_elf")
    reflex = ReflexEngine(playbook=playbook)
    qr = QuickResponseController(config=qr_cfg)
    speech_queue = SpeechQueue(ttl_seconds=4.0, max_size=16)

    # Fake EdgeTTSBackend synthesizer & player that record exact spoken text in playback order
    synthesized_log: list[tuple[str, str]] = []
    played_log: list[str] = []

    async def fake_synth(text: str, voice: str, dest: Path) -> None:
        synthesized_log.append((text, voice))
        dest.write_bytes(text.encode("utf-8"))

    async def fake_play(audio_path: Path) -> None:
        played_log.append(audio_path.read_bytes().decode("utf-8"))

    tts = EdgeTTSBackend(
        voice_en=speech_cfg.voice_en,
        voice_zh=speech_cfg.voice_zh,
        cache_dir=speech_cfg.cache_dir,
        synthesizer=fake_synth,
        player=fake_play,
    )

    # Track VLM request payloads to assert rolling context propagation across turns
    vlm_requests: list[dict[str, Any]] = []
    vlm_responses: list[dict[str, Any]] = [
        # Turn 1: auto_scout detects Orc + fast_tech
        _chat_completion_json(
            {
                "speak": True,
                "priority": "normal",
                "text": "Orc fast tech spotted — prepare Dryads.",
                "enemy_race": "orc",
                "opponent_posture": "fast_tech",
                "is_question": False,
                "default_assumption": None,
                "memory_note": "Orc Blademaster rushing Tier 2 tech",
            }
        ),
        # Turn 2: proactive VLM question while calm
        _chat_completion_json(
            {
                "speak": True,
                "priority": "normal",
                "text": "Is Orc still fast teching? Double-tap 5 yes.",
                "enemy_race": "orc",
                "opponent_posture": "fast_tech",
                "is_question": True,
                "default_assumption": "fast_tech",
                "memory_note": "No Orc expansion spotted at 3:30",
            }
        ),
        # Turn 3: PTT answer
        _chat_completion_json(
            {
                "speak": True,
                "priority": "normal",
                "text": "Expand natural now, then push with Dryads and Bears.",
                "enemy_race": "orc",
                "opponent_posture": "fast_tech",
                "is_question": False,
                "default_assumption": None,
                "memory_note": "Player considering expansion vs tech punish",
            }
        ),
    ]

    def vlm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        vlm_requests.append(body)
        idx = len(vlm_requests) - 1
        return httpx.Response(200, json=vlm_responses[idx])

    respx.post(f"{vlm_base}/chat/completions").mock(side_effect=vlm_handler)
    stt_route = respx.post(f"{stt_base}/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "Should I expand or push his tech?"})
    )

    db_path = tmp_path / "m2_integration.db"
    stt_client = create_stt_client(speech_cfg, vlm_cfg, language="en")
    assert stt_client is not None

    frame_bgr = _make_dummy_frame()

    with SessionStore(db_path) as store:
        session_id = store.start_session(player_race="night_elf", map_name="LastRefuge")

        async with (
            StrategistClient(
                vlm_cfg,
                playbook,
                language="en",
                knowledge=knowledge,
            ) as strategist,
            stt_client,
        ):
            # Seed match start at t=0.0s
            tracker.update(
                GameState(
                    in_game=True,
                    player_race="night_elf",
                    gold=350,
                    lumber=120,
                    food_used=12,
                    food_max=20,
                    upkeep=UpkeepLevel.NONE,
                    activity=ActivityState.BASE_MACRO,
                ),
                now=0.0,
            )

            # -----------------------------------------------------------------
            # Stage 1: auto_scout -> lock enemy_race="orc" + posture="fast_tech"
            # -----------------------------------------------------------------
            scout_state = tracker.update(
                GameState(
                    in_game=True,
                    player_race="night_elf",
                    gold=280,
                    lumber=160,
                    food_used=38,
                    food_max=40,
                    upkeep=UpkeepLevel.NONE,
                    activity=ActivityState.SCOUTING,
                    camera_quadrant="enemy_half",
                    heroes=[HeroState(slot=1, hp_pct=0.9, mana_pct=0.7, alive=True)],
                    minimap_events=[MinimapEvent(kind="enemy_blip", quadrant="enemy_half")],
                ),
                now=150.0,
            )
            assert scout_state.enemy_race is None

            scout_alert = await strategist.advise(
                scout_state,
                frame_bgr,
                trigger_reason="auto_scout",
                now=150.0,
            )
            assert scout_alert is not None
            assert scout_alert.rule_id == "vlm:auto_scout"
            assert scout_alert.priority == AlertPriority.MACRO
            assert strategist.detected_enemy_race == "orc"
            assert strategist.detected_posture == OpponentPosture.FAST_TECH

            # Propagate detected race & posture into MatchTracker
            tracker.set_enemy_race(strategist.detected_enemy_race)
            tracker.set_opponent_posture(strategist.detected_posture)

            assert speech_queue.enqueue(scout_alert, now=150.1) is True
            popped_scout = speech_queue.pop_next(now=150.2)
            assert popped_scout is not None
            await tts.speak(
                popped_scout.text_for("en"),
                lang="en",
                cacheable=popped_scout.cacheable,
            )
            store.log_alert(session_id, popped_scout, lang="en")

            # Verify ReflexEngine sees the updated FAST_TECH posture (suppresses NE 38/40 supply guard)
            post_scout_state = tracker.update(
                GameState(
                    in_game=True,
                    player_race="night_elf",
                    gold=290,
                    lumber=170,
                    food_used=38,
                    food_max=40,
                    upkeep=UpkeepLevel.NONE,
                    activity=ActivityState.BASE_MACRO,
                    heroes=[HeroState(slot=1, hp_pct=0.9, mana_pct=0.7, alive=True)],
                ),
                now=195.0,
            )
            assert post_scout_state.enemy_race == "orc"
            assert post_scout_state.opponent_posture == OpponentPosture.FAST_TECH
            reflex_alerts = reflex.evaluate(post_scout_state, now=195.0)
            assert all(a.rule_id != "supply_guard" for a in reflex_alerts)

            # -----------------------------------------------------------------
            # Stage 2: Proactive VLM question -> AWAITING_ANSWER -> QR_5 resolves
            # -----------------------------------------------------------------
            calm_state = tracker.update(
                GameState(
                    in_game=True,
                    player_race="night_elf",
                    gold=320,
                    lumber=190,
                    food_used=38,
                    food_max=40,
                    upkeep=UpkeepLevel.NONE,
                    activity=ActivityState.BASE_MACRO,
                    heroes=[HeroState(slot=1, hp_pct=0.88, mana_pct=0.6, alive=True)],
                ),
                now=210.0,
            )

            q_alert = await strategist.advise(
                calm_state,
                trigger_reason="periodic",
                now=210.0,
            )
            assert q_alert is not None
            assert q_alert.is_question is True
            assert q_alert.question_id == "vlm_q_1"
            assert q_alert.default_assumption == "fast_tech"

            assert speech_queue.enqueue(q_alert, now=210.1) is True
            popped_q = speech_queue.pop_next(now=210.2)
            assert popped_q is not None
            await tts.speak(popped_q.text_for("en"), lang="en", cacheable=popped_q.cacheable)
            store.log_alert(session_id, popped_q, lang="en")

            qr.open_question(
                popped_q.question_id,
                now_ms=210_500.0,
                default_assumption=popped_q.default_assumption or "standard",
            )
            assert qr.mode == "awaiting_answer"
            assert qr.active_question_id == "vlm_q_1"

            # Player double-taps "5" -> QR_5 resolves question cleanly
            assert qr.on_key_down("5", now_ms=211_000.0, match_elapsed_s=211.0) == []
            qr_events = qr.on_key_down("5", now_ms=211_120.0, match_elapsed_s=211.12)
            assert len(qr_events) == 1
            qr_ev = qr_events[0]
            assert qr_ev.signal_id == "QR_5"
            assert qr_ev.mode == "awaiting_answer"
            assert qr_ev.semantic_action == "answer_a_yes"
            assert qr_ev.question_id == "vlm_q_1"
            assert qr.mode == "idle"
            assert qr.active_question_id is None

            effect = apply_quick_response(qr_ev, tracker, reflex, now_s=211.12)
            assert effect["semantic_action"] == "answer_a_yes"

            store.log_event(
                session_id,
                elapsed_s=qr_ev.match_elapsed_s,
                event_type="quick_response",
                payload=qr_ev.model_dump(),
            )
            strategist.add_memory_note("Player confirmed Orc fast tech via QR_5")

            # -----------------------------------------------------------------
            # Stage 3: Push-to-Talk MicRecorder -> WAV -> STT -> Strategist
            #          PTT_ANSWER preempts queued STRATEGY alert -> EdgeTTS
            # -----------------------------------------------------------------
            # Wire MicRecorder with an injected fake stream feeding 0.5s sine wave PCM
            t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
            pcm_chunk = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)

            class _FakePttStream:
                def __init__(self, *, callback: Any, **kwargs: Any) -> None:
                    del kwargs
                    self._cb = callback
                    self.closed = False

                def start(self) -> None:
                    self._cb(pcm_chunk[:4000], 4000, None, None)
                    self._cb(pcm_chunk[4000:], 4000, None, None)

                def stop(self) -> None:
                    return None

                def close(self) -> None:
                    self.closed = True

            with MicRecorder(
                sample_rate=16000,
                channels=1,
                min_seconds=0.15,
                max_seconds=15.0,
                stream_factory=_FakePttStream,
            ) as recorder:
                assert recorder.start() is True
                wav_bytes = recorder.stop()
            assert wav_bytes is not None

            # Verify cross-origin stt_base_url did NOT inherit VLM API key
            assert stt_client.api_key == ""
            transcript = await stt_client.transcribe(wav_bytes)
            assert stt_route.called
            assert transcript == "Should I expand or push his tech?"

            # Queue a lower-priority STRATEGY alert before PTT arrives
            queued_strategy = VoiceAlert(
                rule_id="vlm:background_tip",
                priority=AlertPriority.STRATEGY,
                text_en="Check shop cooldown for Staff of Preservation.",
                text_zh="注意商店保存权杖冷却。",
                created_at=240.0,
                cooldown_seconds=10.0,
                cacheable=False,
            )
            assert speech_queue.enqueue(queued_strategy, now=240.0) is True

            ptt_state = tracker.update(
                GameState(
                    in_game=True,
                    player_race="night_elf",
                    gold=410,
                    lumber=230,
                    food_used=42,
                    food_max=50,
                    upkeep=UpkeepLevel.NONE,
                    activity=ActivityState.MF_CREEPING,
                    heroes=[HeroState(slot=1, hp_pct=0.82, mana_pct=0.55, alive=True)],
                ),
                now=240.4,
            )
            ptt_alert = await strategist.advise(
                ptt_state,
                frame_bgr,
                trigger_reason="ptt",
                user_question=transcript,
                now=240.5,
            )
            assert ptt_alert is not None
            assert ptt_alert.rule_id == "vlm:ptt"
            assert ptt_alert.priority == AlertPriority.PTT_ANSWER

            # Verify VLM Turn 3 saw enemy_race="orc", posture="fast_tech", user_question, and memory notes
            ptt_user_payload = json.loads(vlm_requests[2]["messages"][1]["content"][0]["text"])
            assert ptt_user_payload["trigger_reason"] == "ptt"
            assert ptt_user_payload["user_question"] == "Should I expand or push his tech?"
            assert ptt_user_payload["enemy_race"] == "orc"
            assert ptt_user_payload["opponent_posture"] == "fast_tech"
            assert "Player confirmed Orc fast tech via QR_5" in ptt_user_payload["memory_notes"]

            assert speech_queue.enqueue(ptt_alert, now=240.5) is True
            assert speech_queue.pending_count(now=240.5) == 2

            # SpeechQueue MUST serve PTT_ANSWER before the older STRATEGY alert!
            first_popped = speech_queue.pop_next(now=240.6)
            assert first_popped is not None
            assert first_popped.priority == AlertPriority.PTT_ANSWER
            assert first_popped.rule_id == "vlm:ptt"

            await tts.speak(
                first_popped.text_for("en"),
                lang="en",
                cacheable=first_popped.cacheable,
            )
            store.log_alert(session_id, first_popped, lang="en")

            second_popped = speech_queue.pop_next(now=240.7)
            assert second_popped is not None
            assert second_popped.priority == AlertPriority.STRATEGY
            assert second_popped.rule_id == "vlm:background_tip"

            store.finish_session(
                session_id,
                result="win",
                enemy_race=tracker.enemy_race,
                notes="M2 async integration verification",
            )

    tts.close()

    # Verify exact spoken playback order via EdgeTTSBackend
    assert played_log == [
        "Orc fast tech spotted — prepare Dryads.",
        "Is Orc still fast teching? Double-tap 5 yes.",
        "Expand natural now, then push with Dryads and Bears.",
    ]
    assert [voice for _, voice in synthesized_log] == [speech_cfg.voice_en] * 3

    # Direct SQLite audit
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        session_row = conn.execute(
            "SELECT player_race, enemy_race, result FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        assert session_row is not None
        assert session_row["player_race"] == "night_elf"
        assert session_row["enemy_race"] == "orc"
        assert session_row["result"] == "win"

        alert_rows = conn.execute(
            "SELECT rule_id, priority, text FROM alerts WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        assert [(r["rule_id"], int(r["priority"])) for r in alert_rows] == [
            ("vlm:auto_scout", int(AlertPriority.MACRO)),
            ("vlm:periodic", int(AlertPriority.STRATEGY)),
            ("vlm:ptt", int(AlertPriority.PTT_ANSWER)),
        ]

        event_rows = conn.execute(
            "SELECT event_type, payload_json FROM match_events WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        assert len(event_rows) == 1
        assert event_rows[0]["event_type"] == "quick_response"
        ev_payload = json.loads(event_rows[0]["payload_json"])
        assert ev_payload["signal_id"] == "QR_5"
        assert ev_payload["mode"] == "awaiting_answer"
        assert ev_payload["semantic_action"] == "answer_a_yes"
        assert ev_payload["question_id"] == "vlm_q_1"
    finally:
        conn.close()
