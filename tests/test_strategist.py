from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
import respx

from war3_solo_coach.brain import (
    StrategistClient,
    StrategistOutput,
    TriggerReason,
    encode_frame_jpeg_b64,
)
from war3_solo_coach.brain.strategist import _make_async_client, parse_strategist_json
from war3_solo_coach.config import VLMConfig
from war3_solo_coach.state import (
    ActivityState,
    AlertPriority,
    CampStatus,
    CreepCampState,
    GameState,
    HeroState,
    MinimapEvent,
    OpponentPosture,
    UpkeepLevel,
    load_knowledge,
    load_playbook,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _chat_completion_response(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _make_sample_state(**overrides: Any) -> GameState:
    base: dict[str, Any] = {
        "in_game": True,
        "elapsed_seconds": 195.0,
        "player_race": "night_elf",
        "enemy_race": None,
        "opponent_posture": OpponentPosture.UNKNOWN,
        "activity": ActivityState.SCOUTING,
        "camera_quadrant": "enemy_half",
        "gold": 280,
        "lumber": 140,
        "lumber_rate_per_min": 185.0,
        "food_used": 28,
        "food_max": 30,
        "upkeep": UpkeepLevel.NONE,
        "heroes": [HeroState(slot=1, hp_pct=0.88, mana_pct=0.65, alive=True)],
        "minimap_events": [MinimapEvent(kind="enemy_blip", quadrant="enemy_half")],
        "camps": {
            "green_1": CreepCampState(
                camp_id="green_1",
                tier="green",
                quadrant="own_main",
                status=CampStatus.CLEARED_BY_ME,
                last_seen_s=120.0,
            ),
            "orange_1": CreepCampState(
                camp_id="orange_1",
                tier="orange",
                quadrant="natural",
                status=CampStatus.ALIVE,
                last_seen_s=190.0,
            ),
        },
    }
    base.update(overrides)
    return GameState(**base)


def _make_frame(width: int = 1920, height: int = 1080) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 1] = 120
    cv2.rectangle(frame, (100, 100), (400, 300), (255, 200, 50), -1)
    return frame


# ---------------------------------------------------------------------------
# 1. encode_frame_jpeg_b64
# ---------------------------------------------------------------------------


def test_encode_frame_jpeg_b64_downscales_and_produces_valid_jpeg() -> None:
    frame = _make_frame(1920, 1080)
    encoded = encode_frame_jpeg_b64(frame, max_width=768, quality=70)

    assert isinstance(encoded, str)
    raw = base64.b64decode(encoded)
    assert raw[:2] == b"\xff\xd8"  # JPEG SOI marker

    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    h, w = decoded.shape[:2]
    assert w <= 768
    assert w == 768
    assert h == 432  # 1080 * (768 / 1920)


def test_encode_frame_jpeg_b64_preserves_smaller_frame_and_supports_bgra() -> None:
    small_bgra = np.full((240, 320, 4), 180, dtype=np.uint8)
    encoded = encode_frame_jpeg_b64(small_bgra, max_width=768, quality=75)
    raw = base64.b64decode(encoded)
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (240, 320)


def test_encode_frame_jpeg_b64_rejects_empty_and_fewer_than_3_channels() -> None:
    with pytest.raises(ValueError):
        encode_frame_jpeg_b64(np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError):
        encode_frame_jpeg_b64(np.zeros((100, 100), dtype=np.uint8))

    with pytest.raises(ValueError):
        encode_frame_jpeg_b64(np.zeros((100, 100, 2), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 2. parse_strategist_json
# ---------------------------------------------------------------------------


def test_parse_strategist_json_handles_plain_fenced_and_prose_wrapped() -> None:
    plain = json.dumps(
        {
            "speak": True,
            "priority": "high",
            "text": "Orc fast tech detected, pressure now",
            "enemy_race": "orc",
            "opponent_posture": "fast_tech",
            "is_question": False,
            "default_assumption": None,
            "memory_note": "3:15 Orc fast tech with BM",
            "extra_ignored_field": "should_not_fail",
        }
    )
    out_plain = parse_strategist_json(plain)
    assert isinstance(out_plain, StrategistOutput)
    assert out_plain.speak is True
    assert out_plain.priority == "high"
    assert out_plain.enemy_race == "orc"
    assert out_plain.opponent_posture == OpponentPosture.FAST_TECH
    assert out_plain.memory_note == "3:15 Orc fast tech with BM"

    fenced = f"```json\n{plain}\n```"
    out_fenced = parse_strategist_json(fenced)
    assert out_fenced is not None
    assert out_fenced.enemy_race == "orc"
    assert out_fenced.opponent_posture == OpponentPosture.FAST_TECH

    bare_fenced = f"```\n{plain}\n```"
    assert parse_strategist_json(bare_fenced) is not None

    prose = f"Sure! Here is my tactical read:\n{plain}\nGood luck in your match!"
    out_prose = parse_strategist_json(prose)
    assert out_prose is not None
    assert out_prose.text == "Orc fast tech detected, pressure now"


def test_parse_strategist_json_normalizes_unknown_values_and_rejects_malformed() -> None:
    fuzzy = json.dumps(
        {
            "speak": True,
            "priority": "normal",
            "text": "Keep scouting their natural",
            "enemy_race": "random_mystery",
            "opponent_posture": "super_weird_cheese",
            "memory_note": "   ",
        }
    )
    out = parse_strategist_json(fuzzy)
    assert out is not None
    assert out.speak is True
    assert out.enemy_race is None
    assert out.opponent_posture is None
    assert out.memory_note is None

    empty_race = json.dumps(
        {
            "speak": False,
            "enemy_race": "",
            "opponent_posture": "",
        }
    )
    out_empty = parse_strategist_json(empty_race)
    assert out_empty is not None
    assert out_empty.enemy_race is None
    assert out_empty.opponent_posture is None

    # Normalized casing / spaces
    spaced = json.dumps(
        {
            "speak": True,
            "priority": "HIGH",
            "text": "Watch Demon Hunter mana",
            "enemy_race": "Night Elf",
            "opponent_posture": "Early Pressure",
        }
    )
    out_spaced = parse_strategist_json(spaced)
    assert out_spaced is not None
    assert out_spaced.priority == "high"
    assert out_spaced.enemy_race == "night_elf"
    assert out_spaced.opponent_posture == OpponentPosture.EARLY_PRESSURE

    assert parse_strategist_json("not json at all") is None
    assert parse_strategist_json("{broken: json") is None
    assert parse_strategist_json("[1, 2, 3]") is None
    assert parse_strategist_json("") is None


# ---------------------------------------------------------------------------
# 3. advise() on auto_scout: payload, race lock, rolling memory cap
# ---------------------------------------------------------------------------


async def test_advise_auto_scout_sends_image_playbook_knowledge_locks_race_and_caps_memory() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    knowledge = load_knowledge(REPO_ROOT / "knowledge" / "war3-solo-coach.md")
    cfg = VLMConfig(
        enabled=True,
        provider="openai_compat",
        base_url="https://vlm.example.test/v1/",
        model="gemini-2.0-flash",
        api_key="secret-test-key",
        timeout_seconds=5.0,
    )
    frame = _make_frame(1280, 720)
    state = _make_sample_state()

    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://vlm.example.test/v1/chat/completions")
        route.side_effect = [
            httpx.Response(
                200,
                json=_chat_completion_response(
                    "```json\n"
                    + json.dumps(
                        {
                            "speak": True,
                            "priority": "normal",
                            "text": "Orc Blademaster scouted, protect Wisps",
                            "enemy_race": "orc",
                            "opponent_posture": "early_pressure",
                            "is_question": False,
                            "memory_note": "Note 1: Orc BM",
                        }
                    )
                    + "\n```"
                ),
            ),
            *[
                httpx.Response(
                    200,
                    json=_chat_completion_response(
                        json.dumps(
                            {
                                "speak": False,
                                "priority": "low",
                                "text": "",
                                "enemy_race": "undead",  # must NOT overwrite locked "orc"
                                "opponent_posture": "fast_tech",
                                "memory_note": f"Note {idx}",
                            }
                        )
                    ),
                )
                for idx in range(2, 8)
            ],
        ]

        async with StrategistClient(
            cfg,
            playbook,
            language="en",
            knowledge=knowledge,
            max_memory_notes=5,
        ) as client:
            trigger: TriggerReason = "auto_scout"
            alert = await client.advise(
                state,
                frame,
                trigger_reason=trigger,
                recent_weaknesses={"supply_guard": 3},
                now=195.0,
            )

            assert alert is not None
            assert alert.rule_id == "vlm:auto_scout"
            assert alert.priority == AlertPriority.MACRO
            assert alert.text_en == "Orc Blademaster scouted, protect Wisps"
            assert alert.text_zh == "Orc Blademaster scouted, protect Wisps"
            assert alert.created_at == pytest.approx(195.0)
            assert alert.cooldown_seconds == pytest.approx(10.0)
            assert alert.cacheable is False
            assert alert.is_question is False
            assert alert.question_id is None

            assert client.detected_enemy_race == "orc"
            assert client.detected_posture == OpponentPosture.EARLY_PRESSURE
            assert client.memory_notes == ("Note 1: Orc BM",)

            # Verify first request headers and body
            first_req = route.calls[0].request
            assert first_req.headers["Authorization"] == "Bearer secret-test-key"
            body = json.loads(first_req.content.decode("utf-8"))
            assert body["model"] == "gemini-2.0-flash"
            sys_msg = body["messages"][0]
            user_msg = body["messages"][1]
            assert sys_msg["role"] == "system"
            assert playbook.name in sys_msg["content"]
            assert playbook.strategist_summary.strip() in sys_msg["content"]
            assert "<= 12 English words" in sys_msg["content"]
            # Knowledge prompt content included
            assert knowledge.prompt_sections()[0].title in sys_msg["content"]

            assert user_msg["role"] == "user"
            assert isinstance(user_msg["content"], list)
            text_parts = [p for p in user_msg["content"] if p["type"] == "text"]
            img_parts = [p for p in user_msg["content"] if p["type"] == "image_url"]
            assert len(text_parts) == 1
            assert len(img_parts) == 1
            assert img_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")

            state_payload = json.loads(text_parts[0]["text"])
            assert state_payload["trigger_reason"] == "auto_scout"
            assert state_payload["recent_weaknesses"] == {"supply_guard": 3}
            assert len(state_payload["camps_cleared"]) == 1
            assert state_payload["camps_cleared"][0]["camp_id"] == "green_1"

            # Subsequent calls: speak=False still updates posture & memory, never overwrites enemy_race
            for step in range(2, 8):
                res = await client.advise(state, None, trigger_reason="periodic", now=200.0 + step)
                assert res is None

            assert client.detected_enemy_race == "orc"
            assert client.detected_posture == OpponentPosture.FAST_TECH
            assert client.memory_notes == (
                "Note 3",
                "Note 4",
                "Note 5",
                "Note 6",
                "Note 7",
            )

            # Second request system prompt should now include orc matchup hint!
            second_body = json.loads(route.calls[1].request.content.decode("utf-8"))
            assert playbook.matchup_hint("orc").strip() in second_body["messages"][0]["content"]
            second_user_payload = json.loads(second_body["messages"][1]["content"][0]["text"])
            assert second_user_payload["enemy_race"] == "orc"
            assert second_user_payload["memory_notes"] == ["Note 1: Orc BM"]

            # reset() clears state cleanly
            client.reset()
            assert client.detected_enemy_race is None
            assert client.detected_posture is None
            assert client.memory_notes == ()


# ---------------------------------------------------------------------------
# 4. advise() on PTT & local Ollama without API key
# ---------------------------------------------------------------------------


async def test_advise_ptt_priority_includes_question_and_omits_auth_for_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WAR3_SOLO_COACH_API_KEY", raising=False)
    playbook = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml")
    cfg = VLMConfig(
        enabled=True,
        provider="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5vl:7b",
        api_key=None,
        api_key_env="WAR3_SOLO_COACH_API_KEY",
        timeout_seconds=4.0,
    )
    state = _make_sample_state(player_race="undead", enemy_race="human")

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps(
                        {
                            "speak": True,
                            "priority": "normal",
                            "text": "先补蜘蛛再升三本",
                        }
                    )
                ),
            )
        )

        async with StrategistClient(cfg, playbook, language="zh") as client:
            alert = await client.advise(
                state,
                None,
                trigger_reason="ptt",
                user_question="现在该补蜘蛛还是直接升三本？",
                now=310.0,
            )

            assert alert is not None
            assert alert.rule_id == "vlm:ptt"
            assert alert.priority == AlertPriority.PTT_ANSWER
            assert alert.text_for("zh") == "先补蜘蛛再升三本"

            req = route.calls[0].request
            assert "authorization" not in {k.lower() for k in req.headers.keys()}
            body = json.loads(req.content.decode("utf-8"))
            assert "<= 15 Chinese chars" in body["messages"][0]["content"]
            user_json = json.loads(body["messages"][1]["content"][0]["text"])
            assert user_json["user_question"] == "现在该补蜘蛛还是直接升三本？"
            assert user_json["trigger_reason"] == "ptt"


# ---------------------------------------------------------------------------
# 5. advise() battle safety during IN_BATTLE
# ---------------------------------------------------------------------------


async def test_advise_in_battle_suppresses_chatter_allows_high_and_forces_no_question() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(
        enabled=True,
        base_url="https://vlm.example.test/v1",
        model="gemini-2.0-flash",
        api_key="k",
    )
    battle_state = _make_sample_state(activity=ActivityState.IN_BATTLE)

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").side_effect = [
            # 1) Normal priority + question during battle -> suppressed
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps(
                        {
                            "speak": True,
                            "priority": "normal",
                            "text": "Should we expand soon?",
                            "is_question": True,
                            "default_assumption": "standard",
                            "memory_note": "Battle note still saved",
                        }
                    )
                ),
            ),
            # 2) High priority + is_question=True during battle -> allowed as CRITICAL, is_question forced False
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps(
                        {
                            "speak": True,
                            "priority": "high",
                            "text": "Use Staff on Demon Hunter now!",
                            "is_question": True,
                            "default_assumption": "standard",
                        }
                    )
                ),
            ),
            # 3) PTT during battle -> allowed as PTT_ANSWER, is_question forced False
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps(
                        {
                            "speak": True,
                            "priority": "normal",
                            "text": "Focus Grunt first then TP",
                            "is_question": True,
                        }
                    )
                ),
            ),
        ]

        async with StrategistClient(cfg, playbook) as client:
            suppressed = await client.advise(battle_state, trigger_reason="periodic", now=250.0)
            assert suppressed is None
            assert client.memory_notes == ("Battle note still saved",)

            urgent = await client.advise(battle_state, trigger_reason="periodic", now=255.0)
            assert urgent is not None
            assert urgent.priority == AlertPriority.CRITICAL
            assert urgent.is_question is False
            assert urgent.question_id is None
            assert urgent.default_assumption is None

            ptt = await client.advise(
                battle_state,
                trigger_reason="ptt",
                user_question="Who do I focus?",
                now=260.0,
            )
            assert ptt is not None
            assert ptt.priority == AlertPriority.PTT_ANSWER
            assert ptt.is_question is False
            assert ptt.question_id is None


# ---------------------------------------------------------------------------
# 6. advise() graceful degradation
# ---------------------------------------------------------------------------


async def test_advise_graceful_degradation_on_errors_disabled_and_not_in_game() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    state = _make_sample_state()

    # Disabled config -> no HTTP call made
    disabled_cfg = VLMConfig(enabled=False, base_url="https://vlm.example.test/v1")
    async with StrategistClient(disabled_cfg, playbook) as client:
        assert await client.advise(state, now=100.0) is None

    # Not in game -> no HTTP call made
    enabled_cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    async with StrategistClient(enabled_cfg, playbook) as client:
        assert await client.advise(_make_sample_state(in_game=False), now=100.0) is None

    # HTTP 500, TimeoutException, malformed content, unexpected JSON shape
    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").side_effect = [
            httpx.Response(500, text="Internal Server Error"),
            httpx.TimeoutException("timed out"),
            httpx.Response(200, json=_chat_completion_response("totally not json")),
            httpx.Response(200, json={"unexpected": "shape"}),
        ]

        async with StrategistClient(enabled_cfg, playbook) as client:
            assert await client.advise(state, now=100.0) is None
            assert await client.advise(state, now=110.0) is None
            assert await client.advise(state, now=120.0) is None
            assert await client.advise(state, now=130.0) is None
            assert client.failure_count == 4
            client.reset()
            assert client.failure_count == 0


# ---------------------------------------------------------------------------
# 7. Proactive question fields & injected http_client & socksio fallback
# ---------------------------------------------------------------------------


async def test_advise_proactive_question_populates_question_metadata() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    state = _make_sample_state(activity=ActivityState.BASE_MACRO)

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").side_effect = [
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps(
                        {
                            "speak": True,
                            "priority": "normal",
                            "text": "Orc fast tech or early pressure?",
                            "is_question": True,
                            "default_assumption": "standard",
                        }
                    )
                ),
            ),
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps(
                        {
                            "speak": True,
                            "priority": "low",
                            "text": "Expanding natural now?",
                            "is_question": True,
                            "default_assumption": "no_expand",
                        }
                    )
                ),
            ),
        ]

        custom_http = httpx.AsyncClient(trust_env=False)
        try:
            async with StrategistClient(cfg, playbook, http_client=custom_http) as client:
                q1 = await client.advise(state, trigger_reason="quick_strategy", now=210.0)
                q2 = await client.advise(state, trigger_reason="periodic", now=240.0)

                assert q1 is not None
                assert q1.rule_id == "vlm:quick_strategy"
                assert q1.priority == AlertPriority.STRATEGY
                assert q1.is_question is True
                assert q1.question_id == "vlm_q_1"
                assert q1.default_assumption == "standard"

                assert q2 is not None
                assert q2.priority == AlertPriority.STRATEGY
                assert q2.is_question is True
                assert q2.question_id == "vlm_q_2"
                assert q2.default_assumption == "no_expand"

            # Caller-owned http_client must NOT be closed by StrategistClient.aclose()
            assert not custom_http.is_closed
        finally:
            await custom_http.aclose()


async def test_advise_priority_mapping_outside_battle() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    calm_state = _make_sample_state(activity=ActivityState.BASE_MACRO)

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").side_effect = [
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps({"speak": True, "priority": "high", "text": "Build towers now"})
                ),
            ),
            httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps({"speak": True, "priority": "normal", "text": "Enemy expanding"})
                ),
            ),
        ]

        async with StrategistClient(cfg, playbook) as client:
            high_calm = await client.advise(calm_state, trigger_reason="periodic", now=220.0)
            quick_scout = await client.advise(calm_state, trigger_reason="quick_scout", now=230.0)

            assert high_calm is not None
            assert high_calm.priority == AlertPriority.MACRO
            assert quick_scout is not None
            assert quick_scout.priority == AlertPriority.MACRO


async def test_make_async_client_falls_back_on_missing_socksio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_async_client = httpx.AsyncClient
    calls: list[dict[str, Any]] = []

    def fake_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        calls.append(kwargs)
        if kwargs.get("trust_env", True):
            raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed.")
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)
    client = _make_async_client(5.0)
    try:
        assert len(calls) == 2
        assert calls[1].get("trust_env") is False
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# 8. Regression tests: schema scanning, thinking blocks, BGRA/dtype, reset race,
#    memory deduplication & owned client lifecycle
# ---------------------------------------------------------------------------


def test_parse_strategist_json_multi_block_preamble_braces_and_rejects_unrelated() -> None:
    # Multi-JSON preamble: skips unrelated {"gold": 280}, finds real strategist block
    multi = 'State {"gold": 280, "lumber": 120}\n{"speak": true, "text": "Pressure Orc natural"}'
    out_multi = parse_strategist_json(multi)
    assert out_multi is not None
    assert out_multi.speak is True
    assert out_multi.text == "Pressure Orc natural"

    # Braces inside a JSON string field are preserved properly
    braces_in_str = 'Analysis: {"speak": true, "text": "Keep {gold} below 400", "memory_note": "check {expo}"}'
    out_braces = parse_strategist_json(braces_in_str)
    assert out_braces is not None
    assert out_braces.text == "Keep {gold} below 400"
    assert out_braces.memory_note == "check {expo}"

    # Unrelated or empty dicts must be rejected
    assert parse_strategist_json("{}") is None
    assert parse_strategist_json('{"error": "rate_limit"}') is None
    assert parse_strategist_json('{"gold": 280, "food": 40}') is None

    # Non-string text must be rejected instead of stringifying lists/dicts into TTS
    assert parse_strategist_json('{"speak": true, "text": ["bad", "list"]}') is None
    assert parse_strategist_json('{"speak": true, "text": {"nested": 1}}') is None


async def test_advise_filters_thinking_and_reasoning_content_blocks() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    state = _make_sample_state()

    list_content_response = {
        "id": "chatcmpl-thinking",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "text": '{"speak": false, "enemy_race": "human", "text": "wrong thought"}',
                        },
                        {
                            "type": "text",
                            "thought": True,
                            "text": '{"speak": false, "enemy_race": "undead", "text": "also hidden"}',
                        },
                        {
                            "type": "reasoning",
                            "text": '{"speak": false, "text": "internal chain"}',
                        },
                        {
                            "type": "output_text",
                            "text": json.dumps(
                                {
                                    "speak": True,
                                    "priority": "normal",
                                    "text": "Orc Blademaster creeping center",
                                    "enemy_race": "orc",
                                }
                            ),
                        },
                    ],
                },
                "finish_reason": "stop",
            }
        ],
    }

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=list_content_response)
        )
        async with StrategistClient(cfg, playbook) as client:
            alert = await client.advise(state, trigger_reason="auto_scout", now=180.0)
            assert alert is not None
            assert alert.text_en == "Orc Blademaster creeping center"
            assert client.detected_enemy_race == "orc"


def test_encode_frame_jpeg_b64_rejects_bad_dtype_channels_and_downscales_bgra() -> None:
    with pytest.raises(ValueError, match="uint8"):
        encode_frame_jpeg_b64(np.zeros((100, 100, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="uint8"):
        encode_frame_jpeg_b64(np.zeros((100, 100, 3), dtype=np.uint16))

    with pytest.raises(ValueError):
        encode_frame_jpeg_b64(np.zeros((100, 100, 5), dtype=np.uint8))

    # Distinct-channel BGRA frame wider than max_width -> downscales & preserves BGR channels
    bgra = np.zeros((1080, 1920, 4), dtype=np.uint8)
    bgra[:, :, 0] = 220  # B
    bgra[:, :, 1] = 40   # G
    bgra[:, :, 2] = 15   # R
    bgra[:, :, 3] = 255  # A

    encoded = encode_frame_jpeg_b64(bgra, max_width=768, quality=90)
    raw = base64.b64decode(encoded)
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (432, 768, 3)
    # Center pixel should stay strongly blue-dominant (B >> G, R)
    b, g, r = decoded[216, 384]
    assert int(b) > 200
    assert int(g) < 60
    assert int(r) < 35


async def test_advise_inflight_reset_discards_stale_response() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    state = _make_sample_state()

    request_started = asyncio.Event()
    allow_response = asyncio.Event()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        request_started.set()
        await allow_response.wait()
        return httpx.Response(
            200,
            json=_chat_completion_response(
                json.dumps(
                    {
                        "speak": True,
                        "priority": "high",
                        "text": "Stale match callout",
                        "enemy_race": "orc",
                        "opponent_posture": "fast_tech",
                        "memory_note": "Stale note from previous match",
                    }
                )
            ),
        )

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").mock(side_effect=slow_handler)

        async with StrategistClient(cfg, playbook) as client:
            task = asyncio.create_task(client.advise(state, trigger_reason="auto_scout", now=200.0))
            await request_started.wait()
            client.reset()
            allow_response.set()

            result = await task
            assert result is None
            assert client.detected_enemy_race is None
            assert client.detected_posture is None
            assert client.memory_notes == ()
            assert client.failure_count == 0


async def test_memory_notes_deduplication_cap_and_owned_client_lifecycle() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    state = _make_sample_state()

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=_chat_completion_response(json.dumps({"speak": False})),
            )
        )

        client = StrategistClient(cfg, playbook, max_memory_notes=3)
        # Deduplication moves existing note to newest and collapses whitespace
        client.add_memory_note("  Orc   fast  tech ")
        client.add_memory_note("BM level 3")
        client.add_memory_note("Orc fast tech")
        assert client.memory_notes == ("BM level 3", "Orc fast tech")

        # Long notes are capped to 160 chars
        long_note = "A" * 200
        client.add_memory_note(long_note)
        assert len(client.memory_notes[-1]) == 160

        async with client:
            await client.advise(state, now=150.0)
            owned_http = client._client
            assert owned_http is not None
            assert not owned_http.is_closed

        # Exiting async with closes owned AsyncClient
        assert owned_http.is_closed
        assert client._client is None

        # Reusing client after close cleanly recreates owned AsyncClient
        await client.advise(state, now=160.0)
        assert client._client is not None
        assert not client._client.is_closed
        await client.aclose()


async def test_advise_handles_invalid_url_and_blank_base_url() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    state = _make_sample_state()

    # Blank base_url short-circuits cleanly without incrementing failure_count
    blank_cfg = VLMConfig(enabled=True, base_url="   ", api_key="k")
    async with StrategistClient(blank_cfg, playbook) as blank_client:
        assert await blank_client.advise(state, now=100.0) is None
        assert blank_client.failure_count == 0

    # Malformed base_url triggers httpx.InvalidURL -> caught gracefully, returns None
    bad_cfg = VLMConfig(enabled=True, base_url="http://[::1", api_key="k")
    async with StrategistClient(bad_cfg, playbook) as bad_client:
        assert await bad_client.advise(state, now=100.0) is None
        assert bad_client.failure_count == 1


async def test_advise_ptt_uses_zero_cooldown_for_back_to_back_questions() -> None:
    from war3_solo_coach.voice.queue import SpeechQueue

    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    state = _make_sample_state()

    with respx.mock(assert_all_called=True) as router:
        router.post("https://vlm.example.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=_chat_completion_response(
                        json.dumps({"speak": True, "priority": "normal", "text": "Answer one"})
                    ),
                ),
                httpx.Response(
                    200,
                    json=_chat_completion_response(
                        json.dumps({"speak": True, "priority": "normal", "text": "Answer two"})
                    ),
                ),
            ]
        )

        queue = SpeechQueue(ttl_seconds=4.0)
        async with StrategistClient(cfg, playbook) as client:
            alert1 = await client.advise(
                state, trigger_reason="ptt", user_question="Q1?", now=200.0
            )
            alert2 = await client.advise(
                state, trigger_reason="ptt", user_question="Q2?", now=202.0
            )
            assert alert1 is not None and alert1.cooldown_seconds == 0.0
            assert alert2 is not None and alert2.cooldown_seconds == 0.0
            assert queue.enqueue(alert1, now=200.0) is True
            assert queue.enqueue(alert2, now=202.0) is True


async def test_advise_merges_vlm_extra_body_without_overwriting_model_or_messages() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
    cfg = VLMConfig(
        enabled=True,
        base_url="https://vlm.example.test/v1",
        model="glm-5.4",
        api_key="k",
        timeout_seconds=10.0,
        extra_body={
            "thinking": {"type": "disabled"},
            "reasoning_effort": "low",
            "temperature": 0.4,
            "model": "should-not-override",
            "messages": [{"role": "user", "content": "hijack"}],
        },
    )
    state = _make_sample_state()

    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://vlm.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=_chat_completion_response(
                    json.dumps({"speak": True, "priority": "normal", "text": "Scout base"})
                ),
            )
        )

        async with StrategistClient(cfg, playbook) as client:
            alert = await client.advise(state, trigger_reason="quick_scout", now=200.0)
            assert alert is not None
            assert alert.text_en == "Scout base"

        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["model"] == "glm-5.4"
        assert sent["messages"][0]["role"] == "system"
        assert sent["temperature"] == 0.4
        assert sent["thinking"] == {"type": "disabled"}
        assert sent["reasoning_effort"] == "low"


def test_strategist_includes_active_patch_in_system_prompt_and_state_summary() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml").for_patch("1.27")
    knowledge = load_knowledge(REPO_ROOT / "knowledge" / "war3-solo-coach.md")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    client = StrategistClient(cfg, playbook, language="zh", patch="1.27", knowledge=knowledge)

    state = _make_sample_state(floating_gold_seconds=14.2, unspent_food_drops=2)
    msgs = client.build_messages(state, trigger_reason="periodic")
    sys_prompt = msgs[0]["content"]
    assert "Active Warcraft III patch: 1.27" in sys_prompt
    assert "PATCH 1.27 OVERRIDES" in sys_prompt
    assert "Trigger discipline:" in sys_prompt
    assert "Shredder 05:00" in sys_prompt
    # Race- and mode-scoped Domain Knowledge pruning
    assert "### A. 暗夜精灵 (NE)" in sys_prompt
    assert "### B. 不死族 (UD)" not in sys_prompt
    assert "录像复盘模式" not in sys_prompt

    payload = json.loads(msgs[1]["content"][0]["text"])
    assert payload["patch"] == "1.27"
    assert payload["floating_gold_s"] == 14.2
    assert payload["unspent_food_drops"] == 2
    assert payload["camps_alive"] == [
        {"camp_id": "orange_1", "tier": "orange", "quadrant": "natural"}
    ]


def test_strategist_undead_patch_127_overrides_and_knowledge_pruning() -> None:
    playbook = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml").for_patch("1.27")
    knowledge = load_knowledge(REPO_ROOT / "knowledge" / "war3-solo-coach.md")
    cfg = VLMConfig(enabled=True, base_url="https://vlm.example.test/v1", api_key="k")
    client = StrategistClient(cfg, playbook, language="zh", patch="1.27", knowledge=knowledge)

    state = _make_sample_state(player_race="undead", enemy_race="human")
    msgs = client.build_messages(state, trigger_reason="quick_strategy")
    sys_prompt = msgs[0]["content"]
    assert "PATCH 1.27 OVERRIDES" in sys_prompt
    assert "NO Ritual Dagger in 1.27" in sys_prompt
    assert "56%" in sys_prompt
    assert "### B. 不死族 (UD)" in sys_prompt
    assert "### A. 暗夜精灵 (NE)" not in sys_prompt
