from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from war3_solo_coach.config import SpeechConfig
from war3_solo_coach.state.playbook import RacePlaybook

logger = logging.getLogger(__name__)

_LANG_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _normalize_lang(lang: str) -> str:
    return "zh" if lang.strip().lower().startswith("zh") else "en"


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _voice_matches_lang(voice: object, lang: str) -> bool:
    target = "zh" if lang == "zh" else "en"
    voice_id = str(getattr(voice, "id", "") or "").lower()
    voice_name = str(getattr(voice, "name", "") or "").lower()
    langs = getattr(voice, "languages", None) or []

    for item in langs:
        raw = (
            item.decode("utf-8", errors="ignore") if isinstance(item, bytes) else str(item)
        ).strip().lower()
        cleaned = raw.lstrip("\x00\x01\x02\x03\x04\x05\x06\x07\x08")
        tokens = [tok for tok in _LANG_TOKEN_RE.split(cleaned) if tok]
        if tokens and tokens[0] == target:
            return True

    id_tokens = [tok for tok in _LANG_TOKEN_RE.split(voice_id) if tok]
    name_tokens = [tok for tok in _LANG_TOKEN_RE.split(voice_name) if tok]

    if target == "zh":
        return (
            "zh" in id_tokens
            or "chs" in id_tokens
            or "chinese" in name_tokens
            or "mandarin" in name_tokens
            or "huihui" in name_tokens
            or "xiaoxiao" in name_tokens
        )
    return "en" in id_tokens or "english" in name_tokens


@runtime_checkable
class TTSBackend(Protocol):
    async def speak(self, text: str, lang: str = "en", *, cacheable: bool = False) -> None: ...

    async def pre_cache(self, phrases: list[tuple[str, str]]) -> int: ...

    def close(self) -> None: ...


class ConsoleTTSBackend:
    """In-memory / console TTS backend for testing and headless fallback."""

    def __init__(self, echo: bool = False) -> None:
        self.echo: bool = echo
        self.spoken: list[tuple[str, str]] = []

    async def speak(self, text: str, lang: str = "en", *, cacheable: bool = False) -> None:
        del cacheable
        cleaned = text.strip()
        if not cleaned:
            return
        norm_lang = _normalize_lang(lang)
        self.spoken.append((cleaned, norm_lang))
        if self.echo:
            print(f"[COACH:{norm_lang}] {cleaned}")

    async def pre_cache(self, phrases: list[tuple[str, str]]) -> int:
        del phrases
        return 0

    def close(self) -> None:
        return None


class Pyttsx3Backend:
    """Offline local TTS backend via pyttsx3 executed safely inside a worker thread."""

    def __init__(self, fallback: TTSBackend | None = None) -> None:
        self.fallback: TTSBackend | None = fallback
        self._lock: asyncio.Lock = asyncio.Lock()

    @staticmethod
    def _speak_sync(text: str, lang: str) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        try:
            voices = engine.getProperty("voices") or []
            for voice in voices:
                if _voice_matches_lang(voice, lang):
                    engine.setProperty("voice", voice.id)
                    break
            engine.say(text)
            engine.runAndWait()
        finally:
            try:
                engine.stop()
            except Exception:
                pass

    async def speak(self, text: str, lang: str = "en", *, cacheable: bool = False) -> None:
        del cacheable
        cleaned = text.strip()
        if not cleaned:
            return
        norm_lang = _normalize_lang(lang)
        try:
            async with self._lock:
                await asyncio.to_thread(self._speak_sync, cleaned, norm_lang)
        except Exception as exc:
            logger.warning("Pyttsx3Backend speak failed (%s): %s", type(exc).__name__, exc)
            if self.fallback is not None:
                await self.fallback.speak(cleaned, norm_lang, cacheable=False)

    async def pre_cache(self, phrases: list[tuple[str, str]]) -> int:
        del phrases
        return 0

    def close(self) -> None:
        if self.fallback is not None:
            self.fallback.close()


class EdgeTTSBackend:
    """Bilingual neural TTS via edge-tts with atomic disk caching and fallback."""

    def __init__(
        self,
        voice_en: str = "en-US-AriaNeural",
        voice_zh: str = "zh-CN-XiaoxiaoNeural",
        cache_dir: str | Path = "cache/voices",
        fallback: TTSBackend | None = None,
        synthesizer: Callable[[str, str, Path], Awaitable[None]] | None = None,
        player: Callable[[Path], Awaitable[None]] | None = None,
    ) -> None:
        self.voice_en: str = voice_en
        self.voice_zh: str = voice_zh
        self.cache_dir: Path = Path(cache_dir)
        self.fallback: TTSBackend | None = fallback
        self._synthesizer: Callable[[str, str, Path], Awaitable[None]] = (
            synthesizer if synthesizer is not None else self._default_synthesize
        )
        self._player: Callable[[Path], Awaitable[None]] = (
            player if player is not None else self._default_play
        )
        self._play_lock: asyncio.Lock = asyncio.Lock()
        self._synth_locks: dict[Path, asyncio.Lock] = {}

    def voice_for(self, lang: str) -> str:
        return self.voice_zh if _normalize_lang(lang) == "zh" else self.voice_en

    def cache_path_for(self, text: str, lang: str) -> Path:
        cleaned = text.strip()
        norm_lang = _normalize_lang(lang)
        voice = self.voice_for(norm_lang)
        digest = hashlib.sha256(f"{voice}:{cleaned}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / norm_lang / f"{digest}.mp3"

    def _get_synth_lock(self, cache_path: Path) -> asyncio.Lock:
        lock = self._synth_locks.get(cache_path)
        if lock is None:
            lock = asyncio.Lock()
            self._synth_locks[cache_path] = lock
        return lock

    @staticmethod
    def _has_valid_cache(cache_path: Path) -> bool:
        return cache_path.exists() and cache_path.stat().st_size > 0

    @staticmethod
    async def _default_synthesize(text: str, voice: str, dest_path: Path) -> None:
        import edge_tts

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f".{dest_path.stem}.{uuid.uuid4().hex[:8]}.part.mp3"
        try:
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(str(tmp_path))
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RuntimeError(f"edge_tts produced empty audio file: {dest_path.name}")
            tmp_path.replace(dest_path)
        except BaseException:
            _safe_unlink(tmp_path)
            raise

    @staticmethod
    def _play_sync(audio_path: Path) -> None:
        import sounddevice as sd
        import soundfile as sf

        data, sample_rate = sf.read(str(audio_path), dtype="float32")
        sd.play(data, sample_rate)
        sd.wait()

    async def _default_play(self, audio_path: Path) -> None:
        await asyncio.to_thread(self._play_sync, audio_path)

    async def _synthesize_atomic(self, text: str, lang: str, dest_path: Path) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f".{dest_path.stem}.{uuid.uuid4().hex[:8]}.tmp.mp3"
        voice = self.voice_for(lang)
        try:
            await self._synthesizer(text, voice, tmp_path)
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RuntimeError(f"Synthesizer produced empty audio for {dest_path.name}")
            tmp_path.replace(dest_path)
        except BaseException:
            _safe_unlink(tmp_path)
            raise

    async def _ensure_cached(self, text: str, lang: str, cache_path: Path) -> bool:
        if self._has_valid_cache(cache_path):
            return False
        async with self._get_synth_lock(cache_path):
            if self._has_valid_cache(cache_path):
                return False
            await self._synthesize_atomic(text, lang, cache_path)
            return True

    async def _play_path(self, audio_path: Path) -> None:
        async with self._play_lock:
            await self._player(audio_path)

    async def speak(self, text: str, lang: str = "en", *, cacheable: bool = False) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        norm_lang = _normalize_lang(lang)

        try:
            if cacheable:
                cache_path = self.cache_path_for(cleaned, norm_lang)
                await self._ensure_cached(cleaned, norm_lang, cache_path)
                await self._play_path(cache_path)
            else:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                try:
                    await self._synthesizer(cleaned, self.voice_for(norm_lang), tmp_path)
                    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                        raise RuntimeError("Synthesizer produced empty temporary audio file")
                    await self._play_path(tmp_path)
                finally:
                    _safe_unlink(tmp_path)
        except Exception as exc:
            logger.warning("EdgeTTSBackend speak failed (%s): %s", type(exc).__name__, exc)
            if self.fallback is not None:
                await self.fallback.speak(cleaned, norm_lang, cacheable=False)

    async def pre_cache(self, phrases: list[tuple[str, str]]) -> int:
        seen: set[tuple[str, str]] = set()
        newly_cached = 0

        for raw_text, raw_lang in phrases:
            cleaned = raw_text.strip()
            if not cleaned:
                continue
            norm_lang = _normalize_lang(raw_lang)
            key = (cleaned, norm_lang)
            if key in seen:
                continue
            seen.add(key)

            cache_path = self.cache_path_for(cleaned, norm_lang)
            if self._has_valid_cache(cache_path):
                continue

            try:
                if await self._ensure_cached(cleaned, norm_lang, cache_path):
                    newly_cached += 1
            except Exception as exc:
                logger.warning(
                    "EdgeTTSBackend pre_cache failed for (%r, %r) (%s): %s",
                    cleaned,
                    norm_lang,
                    type(exc).__name__,
                    exc,
                )

        return newly_cached

    def close(self) -> None:
        if self.fallback is not None:
            self.fallback.close()


def create_tts_backend(config: SpeechConfig) -> TTSBackend:
    """Create the configured TTS backend with offline fallback chain."""
    engine = config.tts_engine
    if engine == "console":
        return ConsoleTTSBackend()
    if engine == "pyttsx3":
        return Pyttsx3Backend(fallback=ConsoleTTSBackend())
    if engine == "edge":
        return EdgeTTSBackend(
            voice_en=config.voice_en,
            voice_zh=config.voice_zh,
            cache_dir=config.cache_dir,
            fallback=Pyttsx3Backend(fallback=ConsoleTTSBackend()),
        )
    raise ValueError(f"Unsupported tts_engine: {engine!r}")


def collect_cacheable_phrases(
    playbook: RacePlaybook,
    *,
    language: str | None = None,
) -> list[tuple[str, str]]:
    """Collect deduplicated bilingual phrases for Tier 1 reflex alerts, checkpoints, and QR acks."""
    candidates: list[tuple[str, str]] = [
        # Fixed Tier 1 reflex alerts
        (f"Supply tight — build {playbook.supply_building_en}", "en"),
        (f"人口紧张，补{playbook.supply_building_zh}", "zh"),
        ("At 50 food — bank gold before breaking upkeep", "en"),
        ("卡50人口攒钱，攒够关键项再破维护", "zh"),
        ("Floating gold — spend on tech, units, or items", "en"),
        ("余钱过多，立刻攀科技、出兵或买道具", "zh"),
        ("Base under attack! Defend now!", "en"),
        ("主矿遇袭，立刻回防！", "zh"),
        ("Hero low HP! Pull back or heal!", "en"),
        ("英雄残血！立刻拉扯或交保命！", "zh"),
        (f"Lumber rate low — add {playbook.lumber_worker_en}s before Tier 3", "en"),
        (f"采木偏慢，升三本前补{playbook.lumber_worker_zh}", "zh"),
        (f"Early losses slowed lumber — add {playbook.lumber_worker_en}s before Tier 3", "en"),
        (f"前期掉单位导致采木慢，升三本前补{playbook.lumber_worker_zh}", "zh"),
        ("Creep-jack risk! Pull creeps or back off", "en"),
        ("有被抓练级风险，立刻拉怪或撤退", "zh"),
    ]

    if playbook.race == "undead":
        candidates.extend(
            [
                ("Idle Acolyte — check mine or base", "en"),
                ("有空闲侍僧，检查金矿或基地", "zh"),
                ("Build 5th Ziggurat before morphing Destroyers", "en"),
                ("变毁灭额外占2人口，先补第5座通灵塔", "zh"),
            ]
        )
    else:
        candidates.extend(
            [
                (f"Idle {playbook.lumber_worker_en} — send to lumber", "en"),
                (f"有空闲{playbook.lumber_worker_zh}，拉去采木", "zh"),
            ]
        )

    # Playbook checkpoints
    for cp in playbook.checkpoints:
        candidates.append((cp.text_en, "en"))
        candidates.append((cp.text_zh, "zh"))

    # Quick-Response confirmations
    candidates.extend(
        [
            ("Got it, tech.", "en"),
            ("收到，科技", "zh"),
            ("Got it, rush.", "en"),
            ("收到，压制", "zh"),
            ("Got it, expo.", "en"),
            ("收到，开矿", "zh"),
            ("Scouting.", "en"),
            ("正在侦察", "zh"),
            ("Checking.", "en"),
            ("正在分析", "zh"),
            ("Muted.", "en"),
            ("已静音", "zh"),
            ("Got it.", "en"),
            ("收到", "zh"),
            ("Repeating.", "en"),
            ("重复一遍", "zh"),
            ("Cancelled.", "en"),
            ("已取消", "zh"),
            ("Match reset.", "en"),
            ("已重置对局", "zh"),
        ]
    )

    target_lang = _normalize_lang(language) if language is not None else None
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_text, raw_lang in candidates:
        cleaned = raw_text.strip()
        if not cleaned:
            continue
        norm_lang = _normalize_lang(raw_lang)
        if target_lang is not None and norm_lang != target_lang:
            continue
        pair = (cleaned, norm_lang)
        if pair not in seen:
            seen.add(pair)
            deduped.append(pair)

    return deduped
