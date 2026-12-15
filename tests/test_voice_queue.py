from __future__ import annotations

import asyncio
import hashlib
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import war3_solo_coach.voice as voice_pkg
from war3_solo_coach.config import SpeechConfig
from war3_solo_coach.state.models import AlertPriority, VoiceAlert
from war3_solo_coach.state.playbook import load_playbook
from war3_solo_coach.voice.queue import SpeechQueue
from war3_solo_coach.voice.tts import (
    ConsoleTTSBackend,
    EdgeTTSBackend,
    Pyttsx3Backend,
    TTSBackend,
    _voice_matches_lang,
    collect_cacheable_phrases,
    create_tts_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_alert(
    rule_id: str,
    priority: AlertPriority,
    created_at: float = 0.0,
    cooldown_seconds: float = 15.0,
    text_en: str | None = None,
    text_zh: str | None = None,
) -> VoiceAlert:
    return VoiceAlert(
        rule_id=rule_id,
        priority=priority,
        text_en=text_en or f"Alert {rule_id}",
        text_zh=text_zh or f"提醒 {rule_id}",
        created_at=created_at,
        cooldown_seconds=cooldown_seconds,
    )


# ---------------------------------------------------------------------------
# SpeechQueue tests
# ---------------------------------------------------------------------------


class TestSpeechQueue:
    def test_constructor_validation(self) -> None:
        with pytest.raises(ValueError):
            SpeechQueue(ttl_seconds=0.0)
        with pytest.raises(ValueError):
            SpeechQueue(ttl_seconds=-1.0)
        with pytest.raises(ValueError):
            SpeechQueue(ttl_seconds=math.nan)
        with pytest.raises(ValueError):
            SpeechQueue(ttl_seconds=math.inf)
        with pytest.raises(ValueError):
            SpeechQueue(max_size=0)
        with pytest.raises(ValueError):
            SpeechQueue(max_size=-5)
        with pytest.raises(ValueError):
            SpeechQueue(max_size=True)  # type: ignore[arg-type]

    def test_priority_ordering_and_fifo_tie_breaking(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0, max_size=16)

        assert queue.enqueue(_make_alert("strat_1", AlertPriority.STRATEGY, created_at=10.0), now=10.0)
        assert queue.enqueue(_make_alert("macro_1", AlertPriority.MACRO, created_at=10.1), now=10.1)
        assert queue.enqueue(_make_alert("strat_2", AlertPriority.STRATEGY, created_at=10.2), now=10.2)
        assert queue.enqueue(_make_alert("ptt_1", AlertPriority.PTT_ANSWER, created_at=10.3), now=10.3)
        assert queue.enqueue(_make_alert("crit_1", AlertPriority.CRITICAL, created_at=10.4), now=10.4)
        assert queue.enqueue(_make_alert("macro_2", AlertPriority.MACRO, created_at=10.5), now=10.5)
        assert queue.enqueue(_make_alert("crit_2", AlertPriority.CRITICAL, created_at=10.6), now=10.6)

        assert queue.pending_count() == 7

        popped_ids: list[str] = []
        while (item := queue.pop_next(now=11.0)) is not None:
            popped_ids.append(item.rule_id)

        assert popped_ids == [
            "crit_1",
            "crit_2",
            "ptt_1",
            "macro_1",
            "macro_2",
            "strat_1",
            "strat_2",
        ]
        assert queue.pop_next(now=11.0) is None
        assert queue.pending_count() == 0

    def test_per_rule_cooldown_suppression_and_expiry(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        a1 = _make_alert("supply_guard", AlertPriority.MACRO, created_at=10.0, cooldown_seconds=15.0)
        a2 = _make_alert("supply_guard", AlertPriority.MACRO, created_at=20.0, cooldown_seconds=15.0)
        a3 = _make_alert("other_rule", AlertPriority.MACRO, created_at=20.0, cooldown_seconds=15.0)
        a4 = _make_alert("supply_guard", AlertPriority.MACRO, created_at=25.0, cooldown_seconds=15.0)

        assert queue.enqueue(a1, now=10.0) is True
        # Within 15s cooldown -> rejected
        assert queue.enqueue(a2, now=20.0) is False
        # Different rule_id -> accepted
        assert queue.enqueue(a3, now=20.0) is True
        # Exactly at 15s boundary (25.0 - 10.0 == 15.0, not < 15.0) -> accepted
        assert queue.enqueue(a4, now=25.0) is True

        # At now=25.0, a1 (created_at=10.0) and a3 (created_at=20.0) are expired (>4s), only a4 remains
        popped = queue.pop_next(now=25.0)
        assert popped is not None
        assert popped.rule_id == "supply_guard"
        assert popped.created_at == 25.0
        assert queue.pop_next(now=25.0) is None

    def test_ttl_drops_stale_alerts_on_enqueue_and_pop_next(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        # Already stale on enqueue (14.1 - 10.0 = 4.1 > 4.0)
        stale = _make_alert("stale_rule", AlertPriority.CRITICAL, created_at=10.0, cooldown_seconds=10.0)
        assert queue.enqueue(stale, now=14.1) is False
        assert queue.pending_count() == 0

        # Rejected stale alert must NOT trigger cooldown for stale_rule
        fresh_same_rule = _make_alert("stale_rule", AlertPriority.CRITICAL, created_at=14.0, cooldown_seconds=10.0)
        assert queue.enqueue(fresh_same_rule, now=14.1) is True

        # Exact TTL boundary (18.0 - 14.0 == 4.0) is still valid
        assert queue.pending_count(now=18.0) == 1

        # Enqueue a newer lower-priority alert
        newer = _make_alert("macro_fresh", AlertPriority.MACRO, created_at=16.0, cooldown_seconds=10.0)
        assert queue.enqueue(newer, now=16.5) is True

        # At t=18.5: stale_rule (created 14.0, age 4.5 > 4.0) expires; macro_fresh (age 2.5 <= 4.0) survives
        assert queue.pending_count(now=18.5) == 1
        popped = queue.pop_next(now=18.5)
        assert popped is not None
        assert popped.rule_id == "macro_fresh"
        assert queue.pop_next(now=18.5) is None

    def test_max_size_evicts_lowest_priority_oldest_and_prunes_expired_first(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0, max_size=2)

        assert queue.enqueue(_make_alert("s1", AlertPriority.STRATEGY, created_at=10.0), now=10.0) is True
        assert queue.enqueue(_make_alert("s2", AlertPriority.STRATEGY, created_at=10.5), now=10.5) is True
        assert queue.pending_count() == 2

        # Incoming MACRO should evict lowest-priority oldest (s1), keeping s2 and m1
        assert queue.enqueue(_make_alert("m1", AlertPriority.MACRO, created_at=11.0), now=11.0) is True
        assert queue.pending_count() == 2

        # Incoming CRITICAL should evict s2, keeping m1 and c1
        assert queue.enqueue(_make_alert("c1", AlertPriority.CRITICAL, created_at=11.5), now=11.5) is True
        assert queue.pending_count() == 2

        # Queue now has [c1 (CRITICAL), m1 (MACRO)]. A new STRATEGY should be rejected WITHOUT setting cooldown!
        s3 = _make_alert("s3", AlertPriority.STRATEGY, created_at=12.0, cooldown_seconds=30.0)
        assert queue.enqueue(s3, now=12.0) is False
        assert queue.pending_count() == 2

        # Pop c1 to free space, then re-enqueue s3 immediately -> must succeed because cooldown wasn't set!
        first = queue.pop_next(now=12.1)
        assert first is not None and first.rule_id == "c1"
        assert queue.enqueue(s3, now=12.2) is True

        # Next pops: m1 then s3
        second = queue.pop_next(now=12.3)
        third = queue.pop_next(now=12.4)
        assert second is not None and second.rule_id == "m1"
        assert third is not None and third.rule_id == "s3"

    def test_max_size_prunes_expired_items_before_evicting_fresh(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0, max_size=2)

        assert queue.enqueue(_make_alert("c_old", AlertPriority.CRITICAL, created_at=10.0), now=10.0) is True
        assert queue.enqueue(_make_alert("m_fresh", AlertPriority.MACRO, created_at=13.0), now=13.0) is True

        # At t=15.0, c_old is expired (age 5.0 > 4.0) while m_fresh is still fresh (age 2.0)
        # Even a low-priority STRATEGY alert must be accepted because c_old is pruned first!
        assert queue.enqueue(_make_alert("s_new", AlertPriority.STRATEGY, created_at=15.0), now=15.0) is True
        assert queue.pending_count(now=15.0) == 2

        a = queue.pop_next(now=15.0)
        b = queue.pop_next(now=15.0)
        assert a is not None and a.rule_id == "m_fresh"
        assert b is not None and b.rule_id == "s_new"

    def test_clear_preserves_cooldown_while_reset_clears_everything(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        assert queue.enqueue(
            _make_alert("rule_a", AlertPriority.MACRO, created_at=10.0, cooldown_seconds=20.0),
            now=10.0,
        ) is True
        queue.clear()
        assert queue.pending_count() == 0

        # Cooldown preserved after clear()
        assert queue.enqueue(
            _make_alert("rule_a", AlertPriority.MACRO, created_at=15.0, cooldown_seconds=20.0),
            now=15.0,
        ) is False

        # reset() clears cooldown history and monotonic clock
        queue.reset()
        assert queue.enqueue(
            _make_alert("rule_a", AlertPriority.MACRO, created_at=1.0, cooldown_seconds=20.0),
            now=1.0,
        ) is True
        popped = queue.pop_next(now=1.5)
        assert popped is not None and popped.rule_id == "rule_a"

    def test_monotonic_clock_safety_and_non_finite_rejection(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        with pytest.raises(ValueError):
            queue.enqueue(_make_alert("r1", AlertPriority.MACRO, created_at=0.0), now=math.nan)
        with pytest.raises(ValueError):
            queue.pop_next(now=math.inf)
        with pytest.raises(ValueError):
            queue.pending_count(now=-math.inf)

        # Advance clock to 20.0
        assert queue.enqueue(_make_alert("r1", AlertPriority.MACRO, created_at=19.0), now=20.0) is True
        # Backwards now=5.0 clamps to 20.0, so alert created at 10.0 is still expired (20.0 - 10.0 > 4.0)
        assert queue.enqueue(_make_alert("r2", AlertPriority.CRITICAL, created_at=10.0), now=5.0) is False
        # Backwards now=5.0 on pop_next clamps to 20.0, r1 (created 19.0) is fresh
        popped = queue.pop_next(now=5.0)
        assert popped is not None and popped.rule_id == "r1"

    def test_zero_cooldown_at_identical_timestamp(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        a1 = _make_alert("rapid", AlertPriority.MACRO, created_at=10.0, cooldown_seconds=0.0, text_en="First")
        a2 = _make_alert("rapid", AlertPriority.MACRO, created_at=10.0, cooldown_seconds=0.0, text_en="Second")

        assert queue.enqueue(a1, now=10.0) is True
        assert queue.enqueue(a2, now=10.0) is True
        assert queue.pending_count(now=10.0) == 2

        first = queue.pop_next(now=10.0)
        second = queue.pop_next(now=10.0)
        assert first is not None and first.text_en == "First"
        assert second is not None and second.text_en == "Second"

    def test_equal_priority_eviction_when_full_max_size_1_and_2(self) -> None:
        # max_size=1: newer same-priority alert replaces oldest
        q1 = SpeechQueue(ttl_seconds=4.0, max_size=1)
        assert q1.enqueue(_make_alert("m1", AlertPriority.MACRO, created_at=10.0), now=10.0) is True
        assert q1.enqueue(_make_alert("m2", AlertPriority.MACRO, created_at=10.5), now=10.5) is True
        assert q1.pending_count() == 1
        popped = q1.pop_next(now=11.0)
        assert popped is not None and popped.rule_id == "m2"
        assert q1.pop_next(now=11.0) is None

        # max_size=2: equal-priority arrival evicts the oldest of the two
        q2 = SpeechQueue(ttl_seconds=4.0, max_size=2)
        assert q2.enqueue(_make_alert("s1", AlertPriority.STRATEGY, created_at=10.0), now=10.0) is True
        assert q2.enqueue(_make_alert("s2", AlertPriority.STRATEGY, created_at=10.5), now=10.5) is True
        assert q2.enqueue(_make_alert("s3", AlertPriority.STRATEGY, created_at=11.0), now=11.0) is True
        assert q2.pending_count() == 2

        first = q2.pop_next(now=11.5)
        second = q2.pop_next(now=11.5)
        assert first is not None and first.rule_id == "s2"
        assert second is not None and second.rule_id == "s3"

    def test_rejects_non_finite_alert_fields_and_bool_now(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        inf_created = VoiceAlert.model_construct(
            rule_id="bad_inf",
            priority=AlertPriority.MACRO,
            text_en="x",
            text_zh="x",
            created_at=math.inf,
            cooldown_seconds=10.0,
        )
        nan_created = VoiceAlert.model_construct(
            rule_id="bad_nan",
            priority=AlertPriority.MACRO,
            text_en="x",
            text_zh="x",
            created_at=math.nan,
            cooldown_seconds=10.0,
        )
        neg_created = VoiceAlert.model_construct(
            rule_id="bad_neg",
            priority=AlertPriority.MACRO,
            text_en="x",
            text_zh="x",
            created_at=-1.0,
            cooldown_seconds=10.0,
        )
        inf_cooldown = VoiceAlert.model_construct(
            rule_id="bad_cd",
            priority=AlertPriority.MACRO,
            text_en="x",
            text_zh="x",
            created_at=1.0,
            cooldown_seconds=math.inf,
        )

        for bad_alert in (inf_created, nan_created, neg_created, inf_cooldown):
            with pytest.raises(ValueError):
                queue.enqueue(bad_alert, now=1.0)

        valid = _make_alert("ok", AlertPriority.MACRO, created_at=1.0)
        with pytest.raises(ValueError):
            queue.enqueue(valid, now=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            queue.pop_next(now=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            queue.pending_count(now=True)  # type: ignore[arg-type]

    def test_pending_count_does_not_advance_monotonic_clock(self) -> None:
        queue = SpeechQueue(ttl_seconds=4.0)

        assert queue.enqueue(_make_alert("fresh", AlertPriority.MACRO, created_at=10.0), now=10.0) is True
        # Inspect far-future pending_count -> 0, but must NOT advance internal _last_now!
        assert queue.pending_count(now=100.0) == 0

        # Popping at now=11.0 must still see "fresh" as unexpired
        popped = queue.pop_next(now=11.0)
        assert popped is not None and popped.rule_id == "fresh"


# ---------------------------------------------------------------------------
# TTS backends & phrase pre-caching tests
# ---------------------------------------------------------------------------


class TestTTSBackends:
    def test_protocol_compliance(self, tmp_path: Path) -> None:
        assert isinstance(ConsoleTTSBackend(), TTSBackend)
        assert isinstance(Pyttsx3Backend(), TTSBackend)
        assert isinstance(EdgeTTSBackend(cache_dir=tmp_path), TTSBackend)

    async def test_console_backend_records_and_ignores_whitespace(self) -> None:
        backend = ConsoleTTSBackend(echo=False)
        await backend.speak("   ", "en")
        await backend.speak("Build Moon Well", "en", cacheable=True)
        await backend.speak("补月亮井", "zh-CN", cacheable=False)

        assert backend.spoken == [("Build Moon Well", "en"), ("补月亮井", "zh")]
        assert await backend.pre_cache([("Build Moon Well", "en")]) == 0
        backend.close()

    async def test_edge_tts_cacheable_synthesizes_once_and_reuses_cache(self, tmp_path: Path) -> None:
        synth_calls: list[tuple[str, str, Path]] = []
        play_calls: list[Path] = []

        async def fake_synthesizer(text: str, voice: str, dest: Path) -> None:
            synth_calls.append((text, voice, dest))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"ID3-fake-mp3-data")

        async def fake_player(path: Path) -> None:
            assert path.exists() and path.stat().st_size > 0
            play_calls.append(path)

        backend = EdgeTTSBackend(
            voice_en="en-US-AriaNeural",
            voice_zh="zh-CN-XiaoxiaoNeural",
            cache_dir=tmp_path,
            synthesizer=fake_synthesizer,
            player=fake_player,
        )

        # First call synthesizes and caches
        await backend.speak("Supply tight — build Moon Well", "en", cacheable=True)
        assert len(synth_calls) == 1
        assert synth_calls[0][0] == "Supply tight — build Moon Well"
        assert synth_calls[0][1] == "en-US-AriaNeural"

        expected_path = backend.cache_path_for("Supply tight — build Moon Well", "en")
        assert expected_path.exists()
        assert expected_path.stat().st_size > 0
        assert play_calls == [expected_path]

        # Second call hits disk cache with 0 extra synthesizer calls
        await backend.speak("Supply tight — build Moon Well", "en", cacheable=True)
        assert len(synth_calls) == 1
        assert play_calls == [expected_path, expected_path]

        # Whitespace-only input is ignored
        await backend.speak("   \t\n ", "en", cacheable=True)
        assert len(synth_calls) == 1
        assert len(play_calls) == 2

    async def test_edge_tts_non_cacheable_uses_temp_file_and_cleans_up(self, tmp_path: Path) -> None:
        synth_paths: list[Path] = []
        played_paths: list[Path] = []

        async def fake_synthesizer(text: str, voice: str, dest: Path) -> None:
            synth_paths.append(dest)
            dest.write_bytes(b"temp-mp3-audio")

        async def fake_player(path: Path) -> None:
            assert path.exists()
            assert path.suffix == ".mp3"
            played_paths.append(path)

        backend = EdgeTTSBackend(
            cache_dir=tmp_path,
            synthesizer=fake_synthesizer,
            player=fake_player,
        )

        await backend.speak("Enemy went fast tech, expand now.", "en", cacheable=False)

        assert len(synth_paths) == 1
        assert len(played_paths) == 1
        assert played_paths[0] == synth_paths[0]
        # Temp file cleaned up in finally
        assert not played_paths[0].exists()
        # Nothing written into cache_dir
        assert list(tmp_path.rglob("*.mp3")) == []

    async def test_edge_tts_pre_cache_skips_existing_and_counts_new(self, tmp_path: Path) -> None:
        synth_calls: list[tuple[str, str]] = []

        async def fake_synthesizer(text: str, voice: str, dest: Path) -> None:
            synth_calls.append((text, voice))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"cached-mp3-bytes")

        backend = EdgeTTSBackend(
            cache_dir=tmp_path,
            synthesizer=fake_synthesizer,
        )

        phrases = [
            ("Got it, tech.", "en"),
            ("收到，科技", "zh"),
            ("Got it, tech.", "en"),  # duplicate
            ("   ", "en"),  # empty
        ]
        first_count = await backend.pre_cache(phrases)
        assert first_count == 2
        assert len(synth_calls) == 2

        # Second run with one new phrase skips the 2 already cached
        second_count = await backend.pre_cache(
            [
                ("Got it, tech.", "en"),
                ("收到，科技", "zh"),
                ("Got it, rush.", "en"),
            ]
        )
        assert second_count == 1
        assert len(synth_calls) == 3

        # Zero-byte corrupt cache file gets re-synthesized
        corrupt_path = backend.cache_path_for("Got it, rush.", "en")
        corrupt_path.write_bytes(b"")
        repaired_count = await backend.pre_cache([("Got it, rush.", "en")])
        assert repaired_count == 1
        assert corrupt_path.stat().st_size > 0

    async def test_edge_tts_synthesizer_and_player_errors_fall_back_cleanly(self, tmp_path: Path) -> None:
        fallback = ConsoleTTSBackend()

        async def failing_synthesizer(text: str, voice: str, dest: Path) -> None:
            # Even if partial bytes were written before failure, cache file must not be corrupted
            dest.write_bytes(b"")
            raise RuntimeError("network down")

        async def ok_player(path: Path) -> None:
            raise AssertionError("player should not be called when synthesizer fails")

        backend_synth_fail = EdgeTTSBackend(
            cache_dir=tmp_path,
            fallback=fallback,
            synthesizer=failing_synthesizer,
            player=ok_player,
        )

        await backend_synth_fail.speak("Hero low HP! Pull back or heal!", "en", cacheable=True)
        assert fallback.spoken == [("Hero low HP! Pull back or heal!", "en")]
        assert not backend_synth_fail.cache_path_for("Hero low HP! Pull back or heal!", "en").exists()

        # Now test player error fallback (both cacheable and non-cacheable temp cleanup)
        temp_paths: list[Path] = []

        async def ok_synthesizer(text: str, voice: str, dest: Path) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"valid-mp3")
            temp_paths.append(dest)

        async def failing_player(path: Path) -> None:
            raise OSError("no audio device")

        backend_play_fail = EdgeTTSBackend(
            cache_dir=tmp_path,
            fallback=fallback,
            synthesizer=ok_synthesizer,
            player=failing_player,
        )

        await backend_play_fail.speak("主矿遇袭，立刻回防！", "zh", cacheable=False)
        assert fallback.spoken[-1] == ("主矿遇袭，立刻回防！", "zh")
        assert len(temp_paths) == 1
        assert not temp_paths[0].exists()

    def test_create_tts_backend_factory(self, tmp_path: Path) -> None:
        console = create_tts_backend(SpeechConfig(tts_engine="console"))
        assert isinstance(console, ConsoleTTSBackend)

        offline = create_tts_backend(SpeechConfig(tts_engine="pyttsx3"))
        assert isinstance(offline, Pyttsx3Backend)
        assert isinstance(offline.fallback, ConsoleTTSBackend)

        edge = create_tts_backend(
            SpeechConfig(
                tts_engine="edge",
                voice_en="en-US-GuyNeural",
                voice_zh="zh-CN-YunxiNeural",
                cache_dir=str(tmp_path / "voices"),
            )
        )
        assert isinstance(edge, EdgeTTSBackend)
        assert edge.voice_en == "en-US-GuyNeural"
        assert edge.voice_zh == "zh-CN-YunxiNeural"
        assert edge.cache_dir == tmp_path / "voices"
        assert isinstance(edge.fallback, Pyttsx3Backend)
        assert isinstance(edge.fallback.fallback, ConsoleTTSBackend)

    def test_collect_cacheable_phrases_night_elf_and_undead(self) -> None:
        ne_playbook = load_playbook(REPO_ROOT / "playbooks" / "night_elf.yaml")
        ud_playbook = load_playbook(REPO_ROOT / "playbooks" / "undead.yaml")

        ne_phrases = collect_cacheable_phrases(ne_playbook)
        ud_phrases = collect_cacheable_phrases(ud_playbook)

        # Deduplicated and non-empty
        assert len(ne_phrases) > 0
        assert len(ne_phrases) == len(set(ne_phrases))
        assert len(ud_phrases) > 0
        assert len(ud_phrases) == len(set(ud_phrases))

        # Both EN and ZH phrases present
        assert any(lang == "en" for _, lang in ne_phrases)
        assert any(lang == "zh" for _, lang in ne_phrases)
        assert any(lang == "en" for _, lang in ud_phrases)
        assert any(lang == "zh" for _, lang in ud_phrases)

        # Quick-Response acks included in both
        expected_qr = {
            ("Got it, tech.", "en"),
            ("收到，科技", "zh"),
            ("Got it, rush.", "en"),
            ("收到，压制", "zh"),
            ("Got it, expo.", "en"),
            ("收到，开矿", "zh"),
        }
        assert expected_qr.issubset(set(ne_phrases))
        assert expected_qr.issubset(set(ud_phrases))

        # All playbook checkpoints included
        for cp in ne_playbook.checkpoints:
            assert (cp.text_en, "en") in ne_phrases
            assert (cp.text_zh, "zh") in ne_phrases
        for cp in ud_playbook.checkpoints:
            assert (cp.text_en, "en") in ud_phrases
            assert (cp.text_zh, "zh") in ud_phrases

        # Race-specific Tier 1 alerts
        assert ("Supply tight — build Moon Well", "en") in ne_phrases
        assert ("人口紧张，补月亮井", "zh") in ne_phrases
        assert ("Idle Wisp — send to lumber", "en") in ne_phrases
        assert ("Build 5th Ziggurat before morphing Destroyers", "en") not in ne_phrases

        assert ("Supply tight — build Ziggurat", "en") in ud_phrases
        assert ("人口紧张，补通灵塔", "zh") in ud_phrases
        assert ("Idle Acolyte — check mine or base", "en") in ud_phrases
        assert ("Build 5th Ziggurat before morphing Destroyers", "en") in ud_phrases
        assert ("变毁灭额外占2人口，先补第5座通灵塔", "zh") in ud_phrases

    def test_edge_tts_cache_path_format_and_voice_exports(self, tmp_path: Path) -> None:
        backend = EdgeTTSBackend(
            voice_en="en-US-AriaNeural",
            voice_zh="zh-CN-XiaoxiaoNeural",
            cache_dir=tmp_path,
        )
        en_digest = hashlib.sha256(b"en-US-AriaNeural:Hello").hexdigest()[:16]
        zh_digest = hashlib.sha256("zh-CN-XiaoxiaoNeural:你好".encode("utf-8")).hexdigest()[:16]
        assert backend.cache_path_for("Hello", "en") == tmp_path / "en" / f"{en_digest}.mp3"
        assert backend.cache_path_for("你好", "zh-CN") == tmp_path / "zh" / f"{zh_digest}.mp3"

        # Package re-exports
        for name in (
            "SpeechQueue",
            "TTSBackend",
            "ConsoleTTSBackend",
            "Pyttsx3Backend",
            "EdgeTTSBackend",
            "create_tts_backend",
            "collect_cacheable_phrases",
        ):
            assert hasattr(voice_pkg, name)

    async def test_edge_tts_without_fallback_swallows_errors(self, tmp_path: Path) -> None:
        async def boom(text: str, voice: str, dest: Path) -> None:
            raise RuntimeError("offline")

        backend = EdgeTTSBackend(cache_dir=tmp_path, fallback=None, synthesizer=boom)
        await backend.speak("No fallback configured", "en", cacheable=True)
        backend.close()

    async def test_pyttsx3_backend_serializes_concurrent_calls_and_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fallback = ConsoleTTSBackend()
        backend = Pyttsx3Backend(fallback=fallback)

        active = 0
        max_active = 0
        seen: list[tuple[str, str]] = []

        def fake_speak_sync(text: str, lang: str) -> None:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            time.sleep(0.02)
            seen.append((text, lang))
            active -= 1

        monkeypatch.setattr(backend, "_speak_sync", fake_speak_sync)

        await asyncio.gather(
            backend.speak("First", "en"),
            backend.speak("第二", "zh"),
            backend.speak("   ", "en"),
        )
        assert max_active == 1
        assert sorted(seen) == sorted([("First", "en"), ("第二", "zh")])
        assert await backend.pre_cache([("First", "en")]) == 0

        # When engine fails, delegates cleanly to fallback without raising
        def failing_speak_sync(text: str, lang: str) -> None:
            raise RuntimeError("SAPI init error")

        monkeypatch.setattr(backend, "_speak_sync", failing_speak_sync)
        await backend.speak("Fallback text", "en")
        assert fallback.spoken == [("Fallback text", "en")]
        backend.close()

    async def test_edge_tts_pre_cache_partial_failure_resilience(self, tmp_path: Path) -> None:
        async def flaky_synthesizer(text: str, voice: str, dest: Path) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if text == "raise_me":
                dest.write_bytes(b"partial-before-error")
                raise RuntimeError("transient network error")
            if text == "empty_me":
                dest.write_bytes(b"")
                return
            dest.write_bytes(b"good-mp3-payload")

        backend = EdgeTTSBackend(cache_dir=tmp_path, synthesizer=flaky_synthesizer)
        cached_count = await backend.pre_cache(
            [
                ("raise_me", "en"),
                ("empty_me", "en"),
                ("valid_phrase", "en"),
            ]
        )

        assert cached_count == 1
        assert backend.cache_path_for("valid_phrase", "en").exists()
        assert backend.cache_path_for("valid_phrase", "en").stat().st_size > 0
        assert not backend.cache_path_for("raise_me", "en").exists()
        assert not backend.cache_path_for("empty_me", "en").exists()
        # No leftover orphan .tmp.mp3 files anywhere under cache_dir
        assert list(tmp_path.rglob("*.tmp.mp3")) == []
        assert len(list(tmp_path.rglob("*.mp3"))) == 1

    async def test_edge_tts_concurrent_speak_same_text_single_flight(self, tmp_path: Path) -> None:
        synth_started = asyncio.Event()
        allow_finish = asyncio.Event()
        synth_calls = 0
        played_paths: list[Path] = []

        async def gated_synthesizer(text: str, voice: str, dest: Path) -> None:
            nonlocal synth_calls
            synth_calls += 1
            synth_started.set()
            await allow_finish.wait()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"single-flight-mp3")

        async def fake_player(path: Path) -> None:
            assert path.exists() and path.stat().st_size > 0
            played_paths.append(path)

        backend = EdgeTTSBackend(
            cache_dir=tmp_path,
            synthesizer=gated_synthesizer,
            player=fake_player,
        )

        task1 = asyncio.create_task(backend.speak("Build Moon Well", "en", cacheable=True))
        await synth_started.wait()
        task2 = asyncio.create_task(backend.speak("Build Moon Well", "en", cacheable=True))
        # Give task2 a chance to enter the per-path lock
        await asyncio.sleep(0.01)
        allow_finish.set()

        await asyncio.gather(task1, task2)

        expected = backend.cache_path_for("Build Moon Well", "en")
        assert synth_calls == 1
        assert played_paths == [expected, expected]

    async def test_edge_tts_cancelled_error_cleans_up_temp_files(self, tmp_path: Path) -> None:
        fallback = ConsoleTTSBackend()
        started = asyncio.Event()
        seen_tmp_paths: list[Path] = []

        async def cancellable_synthesizer(text: str, voice: str, dest: Path) -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"in-progress-bytes")
            seen_tmp_paths.append(dest)
            started.set()
            await asyncio.Future()  # wait forever until cancelled

        backend = EdgeTTSBackend(
            cache_dir=tmp_path,
            fallback=fallback,
            synthesizer=cancellable_synthesizer,
        )

        # 1. cacheable=True cancellation cleans up .tmp.mp3 and leaves no cache file
        task_cached = asyncio.create_task(backend.speak("Cancel cached", "en", cacheable=True))
        await started.wait()
        task_cached.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_cached

        assert len(seen_tmp_paths) == 1
        assert not seen_tmp_paths[0].exists()
        assert not backend.cache_path_for("Cancel cached", "en").exists()
        assert list(tmp_path.rglob("*tmp*")) == []
        assert fallback.spoken == []

        # 2. cacheable=False cancellation cleans up temp .mp3
        started.clear()
        task_temp = asyncio.create_task(backend.speak("Cancel temp", "en", cacheable=False))
        await started.wait()
        task_temp.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_temp

        assert len(seen_tmp_paths) == 2
        assert not seen_tmp_paths[1].exists()
        assert fallback.spoken == []

    def test_cache_path_strips_text_and_voice_matcher_avoids_substrings(self, tmp_path: Path) -> None:
        backend = EdgeTTSBackend(cache_dir=tmp_path)
        assert backend.cache_path_for("  Hello  ", "en") == backend.cache_path_for("Hello", "en")

        french_voice = SimpleNamespace(id="french", name="French Voice", languages=[b"fr_FR"])
        english_voice = SimpleNamespace(id="en_us_aria", name="Microsoft Aria English", languages=[b"\x05en-us"])
        chinese_voice = SimpleNamespace(id="zh_cn_huihui", name="Microsoft Huihui Chinese", languages=[b"zh_CN"])

        assert _voice_matches_lang(french_voice, "en") is False
        assert _voice_matches_lang(english_voice, "en") is True
        assert _voice_matches_lang(english_voice, "zh") is False
        assert _voice_matches_lang(chinese_voice, "zh") is True
        assert _voice_matches_lang(chinese_voice, "en") is False


