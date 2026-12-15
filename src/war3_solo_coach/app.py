from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import queue
import time
from types import TracebackType
from typing import Any

import cv2
import numpy as np

from war3_solo_coach.brain.reflex import ReflexEngine
from war3_solo_coach.brain.strategist import StrategistClient, TriggerReason
from war3_solo_coach.capture.base import (
    FrameSource,
    HUDProfile,
    MapCreepProfile,
    load_hud_profile,
    load_map_profile,
)
from war3_solo_coach.capture.screen import (
    WindowsScreenFrameSource,
    enable_windows_dpi_awareness,
)
from war3_solo_coach.config import AppConfig, resolve_resource_path
from war3_solo_coach.perception.activity import ActivityClassifier
from war3_solo_coach.perception.hud import HUDParser
from war3_solo_coach.perception.map_detector import MapDetector, load_map_profiles_from_dir
from war3_solo_coach.perception.minimap import MinimapWatcher
from war3_solo_coach.perception.pause import PauseDetector
from war3_solo_coach.perception.smoother import StateSmoother
from war3_solo_coach.state.knowledge import (
    ExternalReferenceLoader,
    KnowledgeBase,
    load_knowledge,
)
from war3_solo_coach.state.models import (
    AlertPriority,
    CampStatus,
    GameState,
    OpponentPosture,
    QuickResponseEvent,
    VoiceAlert,
)
from war3_solo_coach.state.playbook import RacePlaybook, load_playbook
from war3_solo_coach.state.store import SessionStore
from war3_solo_coach.state.tracker import MatchTracker
from war3_solo_coach.voice.hotkeys import GlobalHotkeyListener, HotkeyBridge
from war3_solo_coach.voice.queue import SpeechQueue
from war3_solo_coach.voice.quick_response import QuickResponseController, apply_quick_response
from war3_solo_coach.voice.stt import MicRecorder, STTClient, create_stt_client
from war3_solo_coach.voice.tts import TTSBackend, create_tts_backend

logger = logging.getLogger(__name__)

QUICK_RESPONSE_ACKS: dict[str, tuple[str, str]] = {
    "set_posture_fast_tech": ("Got it, tech.", "收到，科技"),
    "set_posture_early_pressure": ("Got it, rush.", "收到，压制"),
    "set_posture_fast_expand": ("Got it, expo.", "收到，开矿"),
    "scout_snapshot": ("Scouting.", "正在侦察"),
    "visual_answer_scout": ("Scouting.", "正在侦察"),
    "ask_strategy": ("Checking.", "正在分析"),
    "dismiss_mute": ("Muted.", "已静音"),
    "answer_a_yes": ("Got it.", "收到"),
    "answer_b_no": ("Got it.", "收到"),
    "answer_c_default": ("Got it.", "收到"),
    "repeat_clarify": ("Repeating.", "重复一遍"),
    "cancel_question": ("Cancelled.", "已取消"),
}


@dataclass
class RunSummary:
    """Summary telemetry returned by CoachApp offline and live runners."""

    frames_processed: int = 0
    alerts_emitted: int = 0
    quick_responses: int = 0
    vlm_calls: int = 0
    match_id: int | None = None
    spoken_texts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "frames_processed": self.frames_processed,
            "alerts_emitted": self.alerts_emitted,
            "quick_responses": self.quick_responses,
            "vlm_calls": self.vlm_calls,
            "match_id": self.match_id,
            "spoken_texts": list(self.spoken_texts),
        }


def render_calibrate_frame(
    frame_bgr: np.ndarray,
    profile: HUDProfile,
    out_path: str | Path,
) -> Path:
    """Draw labeled HUDProfile ROI boxes onto a BGR frame and write a PNG safely."""
    overlay = profile.draw_debug_overlay(frame_bgr)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", overlay)
    if not ok or encoded.size == 0:
        raise ValueError(f"Failed to encode calibration preview PNG: {output}")
    output.write_bytes(encoded.tobytes())
    return output


def run_calibrate_on_image(
    image_path: str | Path,
    profile_path: str | Path,
    out_path: str | Path,
) -> Path:
    """Render HUDProfile ROI overlay on an image file (Windows non-ASCII path safe)."""
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")
    raw_bytes = img_path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Image file is empty: {img_path}")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Failed to decode image file: {img_path}")
    profile = load_hud_profile(profile_path)
    return render_calibrate_frame(frame, profile, out_path)


def _resolve_writable_path(raw_path: str | Path, base_dir: Path | None) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or base_dir is None:
        return path
    return Path(base_dir) / path


class CoachApp:
    """Main async orchestrator wiring Tier 1 CV/Reflex, Tier 2 VLM, Quick-Response, PTT, and TTS."""

    def __init__(
        self,
        config: AppConfig,
        *,
        base_dir: Path | None = None,
        frame_source: FrameSource | None = None,
        hud_profile: HUDProfile | None = None,
        map_profile: MapCreepProfile | None = None,
        playbook: RacePlaybook | None = None,
        knowledge: KnowledgeBase | None = None,
        external_refs: ExternalReferenceLoader | None = None,
        store: SessionStore | None = None,
        tts: TTSBackend | None = None,
        stt: STTClient | None = None,
        mic_recorder: MicRecorder | None = None,
        strategist: StrategistClient | None = None,
        hotkey_listener: GlobalHotkeyListener | None = None,
        quick_response: QuickResponseController | None = None,
        speech_queue: SpeechQueue | None = None,
        pause_detector: PauseDetector | None = None,
        map_detector: MapDetector | None = None,
        enable_hotkeys: bool = False,
        enable_vlm: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        enable_trace_log: bool = False,
    ) -> None:
        self.config: AppConfig = config
        self.base_dir: Path | None = Path(base_dir) if base_dir is not None else None
        self._clock: Callable[[], float] = clock
        self._sleep: Callable[[float], Awaitable[None]] | None = sleep
        self._enable_hotkeys: bool = bool(enable_hotkeys)
        self.vlm_enabled: bool = config.vlm.enabled if enable_vlm is None else bool(enable_vlm)
        self._enable_trace_log: bool = bool(enable_trace_log)
        self._log_dir: Path = _resolve_writable_path(config.log_dir, self.base_dir)

        # 1. Profiles, playbook, knowledge
        if hud_profile is not None:
            self.hud_profile = hud_profile
        else:
            profile_path = resolve_resource_path(config.profile, base_dir=self.base_dir)
            self.hud_profile = load_hud_profile(profile_path)

        if map_profile is not None:
            self._pinned_map_profile: MapCreepProfile | None = map_profile
        elif config.map_profile:
            map_path = resolve_resource_path(config.map_profile, base_dir=self.base_dir)
            self._pinned_map_profile = load_map_profile(map_path)
        else:
            self._pinned_map_profile = None

        self.map_profile: MapCreepProfile | None = self._pinned_map_profile

        if map_detector is not None:
            self.map_detector: MapDetector | None = map_detector
        elif self._pinned_map_profile is None:
            maps_dir = resolve_resource_path(config.maps_dir, base_dir=self.base_dir)
            self.map_detector = MapDetector(load_map_profiles_from_dir(maps_dir))
        else:
            self.map_detector = None

        if playbook is not None:
            self.playbook = playbook
        else:
            race_file = f"{config.race.strip().lower()}.yaml"
            playbook_path = resolve_resource_path(
                Path(config.playbook_dir) / race_file,
                base_dir=self.base_dir,
            )
            self.playbook = load_playbook(playbook_path).for_patch(config.patch)

        if knowledge is not None:
            self.knowledge: KnowledgeBase | None = knowledge
        else:
            kb_path = resolve_resource_path(config.knowledge_path, base_dir=self.base_dir)
            if kb_path.is_file():
                self.knowledge = load_knowledge(kb_path)
            else:
                logger.debug("Knowledge file not found at %s; continuing without knowledge prompt", kb_path)
                self.knowledge = None

        if external_refs is not None:
            self.external_refs: ExternalReferenceLoader | None = external_refs
        elif config.external_references:
            self.external_refs = ExternalReferenceLoader(
                config.external_references,
                base_dir=self.base_dir,
            )
        else:
            self.external_refs = None

        # 2. Tier 1 perception, state tracking, reflex, speech queue & hotkey bridge
        #    (constructed before opening SessionStore so validation errors never leak a DB handle)
        self.hud_parser = HUDParser(self.hud_profile)
        self.minimap_watcher = MinimapWatcher(map_profile=self.map_profile)
        self.activity_classifier = ActivityClassifier()
        self.pause_detector: PauseDetector = (
            pause_detector if pause_detector is not None else PauseDetector()
        )
        self.smoother = StateSmoother(window=3)
        self.tracker = MatchTracker(
            player_race=self.playbook.race,
            map_profile=self.map_profile,
        )
        self.reflex = ReflexEngine(self.playbook)
        self.quick_response: QuickResponseController = (
            quick_response if quick_response is not None else QuickResponseController(config.quick_response)
        )
        self.speech_queue: SpeechQueue = (
            speech_queue if speech_queue is not None else SpeechQueue(ttl_seconds=config.speech.ttl_seconds)
        )

        # 3. Thread-safe hotkey bridge & optional listener
        self._hotkey_queue: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self.hotkey_bridge = HotkeyBridge(
            self.quick_response,
            ptt_hotkey=config.speech.ptt_hotkey,
            scout_hotkey=config.speech.scout_hotkey,
            reset_hotkey=config.speech.reset_hotkey,
            pause_hotkey=config.speech.pause_hotkey,
            foreground_checker=self._is_foreground_active,
            on_quick_response=lambda ev: self._hotkey_queue.put(("quick_response", ev)),
            on_ptt_start=lambda: self._hotkey_queue.put(("ptt_start", None)),
            on_ptt_stop=lambda: self._hotkey_queue.put(("ptt_stop", None)),
            on_scout=lambda: self._hotkey_queue.put(("scout", None)),
            on_reset=lambda: self._hotkey_queue.put(("reset", None)),
            on_pause_toggle=lambda: self._hotkey_queue.put(("pause_toggle", None)),
            clock_ms=lambda: float(self._clock()) * 1000.0,
        )
        self.hotkey_listener: GlobalHotkeyListener | None = hotkey_listener

        # 4. Persistence & IO adapters (guard owned SessionStore against partial-init leaks)
        owned_store: SessionStore | None = None
        if store is not None:
            self.store = store
        else:
            if config.db_path == ":memory:":
                db_target: str | Path = ":memory:"
            else:
                db_target = _resolve_writable_path(config.db_path, self.base_dir)
            owned_store = SessionStore(db_target)
            self.store = owned_store

        try:
            if tts is not None:
                self.tts: TTSBackend = tts
            else:
                speech_cfg = config.speech
                if (
                    speech_cfg.tts_engine == "edge"
                    and self.base_dir is not None
                    and not Path(speech_cfg.cache_dir).is_absolute()
                ):
                    speech_cfg = speech_cfg.model_copy(
                        update={"cache_dir": str(self.base_dir / speech_cfg.cache_dir)}
                    )
                self.tts = create_tts_backend(speech_cfg)

            self.frame_source: FrameSource | None = frame_source

            if strategist is not None:
                self.strategist: StrategistClient | None = strategist
            elif self.vlm_enabled:
                self.strategist = StrategistClient(
                    config.vlm,
                    self.playbook,
                    language=config.language,
                    patch=config.patch,
                    knowledge=self.knowledge,
                    external_refs=self.external_refs,
                    jpeg_max_width=config.capture.jpeg_max_width,
                    jpeg_quality=config.capture.jpeg_quality,
                )
            else:
                self.strategist = None

            if stt is not None:
                self.stt: STTClient | None = stt
            elif self.vlm_enabled or (config.speech.stt_base_url or "").strip():
                self.stt = create_stt_client(config.speech, config.vlm, config.language)
            else:
                self.stt = None

            self.mic_recorder: MicRecorder = mic_recorder if mic_recorder is not None else MicRecorder()
        except BaseException:
            if owned_store is not None:
                owned_store.close()
            raise

        # 5. Runtime state & background tasks
        self._closed: bool = False
        self._session_id: int | None = None
        self._last_session_id: int | None = None
        self._match_generation: int = 0
        self._last_wall_now: float = 0.0
        self._last_match_elapsed: float = 0.0
        self._last_vlm_s: float | None = None
        self._last_frame: np.ndarray | None = None
        self._last_state: GameState | None = None
        self._last_camp_statuses: dict[str, CampStatus] = {}
        self._pending_map_detected_event: tuple[str, int, float] | None = None
        self._last_spoken_alert: VoiceAlert | None = None
        self._last_dismissable_rule_id: str | None = None
        self._speaking_rule_id: str | None = None
        self._speaking_alert_dismissed: bool = False
        self._last_question_alert: VoiceAlert | None = None
        self._last_synced_vlm_posture: OpponentPosture | None = None
        self._logged_memory_notes: set[str] = set()
        self._pending_vlm_alerts: list[VoiceAlert] = []

        self._vlm_task: asyncio.Task[None] | None = None
        self._ptt_task: asyncio.Task[None] | None = None
        self._tts_task: asyncio.Task[None] | None = None

        self._frames_processed: int = 0
        self._alerts_emitted: int = 0
        self._quick_responses_count: int = 0
        self._vlm_calls: int = 0
        self._spoken_texts: list[str] = []

    @property
    def session_id(self) -> int | None:
        return self._session_id

    @property
    def summary(self) -> RunSummary:
        return RunSummary(
            frames_processed=self._frames_processed,
            alerts_emitted=self._alerts_emitted,
            quick_responses=self._quick_responses_count,
            vlm_calls=self._vlm_calls,
            match_id=self._session_id if self._session_id is not None else self._last_session_id,
            spoken_texts=list(self._spoken_texts),
        )

    def _is_foreground_active(self) -> bool:
        if not self.config.quick_response.foreground_only:
            return True
        checker = getattr(self.frame_source, "is_war3_foreground", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception as exc:
                logger.debug("Foreground check failed: %s", exc)
                return False
        return True

    def enqueue_quick_response(self, event: QuickResponseEvent) -> None:
        """Thread-safely queue a QuickResponseEvent for processing on the main async loop."""
        self._hotkey_queue.put(("quick_response", event))

    def enqueue_ptt_start(self) -> None:
        """Thread-safely queue a Push-to-Talk start event."""
        self._hotkey_queue.put(("ptt_start", None))

    def enqueue_ptt_stop(self) -> None:
        """Thread-safely queue a Push-to-Talk stop event."""
        self._hotkey_queue.put(("ptt_stop", None))

    def enqueue_scout(self) -> None:
        """Thread-safely queue a manual scout hotkey event."""
        self._hotkey_queue.put(("scout", None))

    def enqueue_reset(self) -> None:
        """Thread-safely queue a manual match reset hotkey event."""
        self._hotkey_queue.put(("reset", None))

    def enqueue_pause_toggle(self) -> None:
        """Thread-safely queue a manual pause/resume toggle hotkey event."""
        self._hotkey_queue.put(("pause_toggle", None))

    async def __aenter__(self) -> CoachApp:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def _ensure_session(self) -> int:
        if self._session_id is None:
            map_name = self.map_profile.map_name if self.map_profile is not None else ""
            self._session_id = self.store.start_session(
                player_race=self.tracker.player_race,
                map_name=map_name,
                enemy_race=self.tracker.enemy_race,
            )
            self._last_session_id = self._session_id
        return self._session_id

    def _finish_active_session(
        self,
        result: str = "completed",
        *,
        enemy_race: str | None = None,
    ) -> None:
        if self._session_id is None:
            return
        sid = self._session_id
        self._session_id = None
        notes = ""
        if self.strategist is not None and self.strategist.memory_notes:
            notes = "; ".join(self.strategist.memory_notes)
        resolved_enemy_race = enemy_race if enemy_race is not None else self.tracker.enemy_race
        try:
            self.store.finish_session(
                sid,
                result=result,
                enemy_race=resolved_enemy_race,
                notes=notes,
            )
        except Exception as exc:
            logger.warning("Failed to finish SQLite session %s: %s", sid, exc)

    def _reset_match_state(self) -> None:
        self._match_generation += 1
        self._last_vlm_s = None
        self._last_camp_statuses.clear()
        self._pending_map_detected_event = None
        self._last_spoken_alert = None
        self._last_dismissable_rule_id = None
        self._speaking_rule_id = None
        self._speaking_alert_dismissed = False
        self._last_question_alert = None
        self._last_synced_vlm_posture = None
        self._logged_memory_notes.clear()
        self._pending_vlm_alerts.clear()
        self.reflex.reset()
        self.speech_queue.reset()
        self.activity_classifier.reset()
        self.pause_detector.reset()
        self.smoother.reset()
        self.hotkey_bridge.reset()
        if self._pinned_map_profile is None:
            if self.map_detector is not None:
                self.map_detector.reset()
            self.map_profile = None
            self.minimap_watcher.set_map_profile(None)
            self.tracker.set_map_profile(None)
        if self.strategist is not None:
            self.strategist.reset()

    def _append_trace(self, payload: dict[str, object]) -> None:
        if not self._enable_trace_log:
            return
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            sid = self._session_id if self._session_id is not None else (self._last_session_id or 0)
            trace_path = self._log_dir / f"session_{sid}.jsonl"
            line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError as exc:
            logger.debug("Failed to write JSONL trace: %s", exc)

    def _open_question_window(
        self,
        question_id: str,
        *,
        default_assumption: str = "standard",
    ) -> None:
        cleaned = question_id.strip() or "question"
        self.hotkey_bridge.open_question(
            cleaned,
            now_ms=self._last_wall_now * 1000.0,
            default_assumption=default_assumption or "standard",
        )

    def _current_match_elapsed(self, fallback: float = 0.0) -> float:
        if self.tracker.match_start_ts is not None:
            return max(0.0, self._last_match_elapsed)
        return max(self._last_match_elapsed, float(fallback), 0.0)

    @staticmethod
    def _log_task_exception(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("Background task failed (%s): %s", type(exc).__name__, exc)

    def _is_vlm_in_flight(self) -> bool:
        return self._vlm_task is not None and not self._vlm_task.done()

    def _recent_weaknesses(self) -> dict[str, int]:
        try:
            return self.store.recent_weakness_summary(
                self.tracker.player_race,
                enemy_race=self.tracker.enemy_race,
            )
        except Exception as exc:
            logger.debug("Could not query recent weaknesses: %s", exc)
            return {}

    async def _execute_vlm_advise(
        self,
        state: GameState,
        frame: np.ndarray | None,
        *,
        trigger_reason: TriggerReason,
        user_question: str | None = None,
        now_s: float = 0.0,
    ) -> VoiceAlert | None:
        if not self.vlm_enabled or self.strategist is None or self._closed:
            return None

        gen = self._match_generation
        weaknesses = self._recent_weaknesses()
        self._vlm_calls += 1
        self._last_vlm_s = max(state.elapsed_seconds, now_s)

        try:
            alert = await self.strategist.advise(
                state,
                frame,
                trigger_reason=trigger_reason,
                user_question=user_question,
                recent_weaknesses=weaknesses,
                now=now_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Strategist call failed (%s): %s", type(exc).__name__, exc)
            return None

        if self._closed or gen != self._match_generation:
            return None

        # Sync inferred enemy race & opponent posture back into MatchTracker
        detected_race = self.strategist.detected_enemy_race
        if detected_race:
            self.tracker.set_enemy_race(detected_race)

        detected_posture = self.strategist.detected_posture
        if (
            detected_posture is not None
            and detected_posture != OpponentPosture.UNKNOWN
            and detected_posture != self._last_synced_vlm_posture
        ):
            self._last_synced_vlm_posture = detected_posture
            self.tracker.set_opponent_posture(detected_posture)

        # Log strategist turn + scouting notes to SQLite (track by value to survive deque(maxlen) eviction)
        event_elapsed = self._current_match_elapsed(fallback=now_s)
        notes = list(self.strategist.memory_notes)
        new_notes = [note for note in notes if note not in self._logged_memory_notes]
        self._logged_memory_notes.update(new_notes)

        if self._session_id is not None:
            try:
                self.store.log_event(
                    self._session_id,
                    event_elapsed,
                    "vlm_advise",
                    {
                        "trigger_reason": trigger_reason,
                        "user_question": user_question,
                        "enemy_race": detected_race,
                        "opponent_posture": detected_posture.value if detected_posture else None,
                        "new_memory_notes": new_notes,
                        "spoke": alert is not None,
                        "text": alert.text_for(self.config.language) if alert is not None else "",
                    },
                )
            except Exception as exc:
                logger.warning("Failed to log vlm_advise event to SQLite: %s", exc)

        if alert is None:
            return None

        # Refresh created_at to delivery time so HTTP latency does not eat the SpeechQueue TTL
        fresh_alert = alert.model_copy(update={"created_at": event_elapsed})
        if fresh_alert.is_question:
            qid = fresh_alert.question_id or fresh_alert.rule_id
            self._open_question_window(
                qid,
                default_assumption=fresh_alert.default_assumption or "standard",
            )
            self._last_question_alert = fresh_alert

        if self.speech_queue.enqueue(fresh_alert, now=event_elapsed):
            self._pending_vlm_alerts.append(fresh_alert)
            return fresh_alert
        return None

    def _schedule_vlm(
        self,
        state: GameState,
        frame: np.ndarray | None,
        *,
        trigger_reason: TriggerReason,
        user_question: str | None = None,
        now_s: float = 0.0,
    ) -> bool:
        if not self.vlm_enabled or self.strategist is None or self._closed:
            return False
        if not state.in_game:
            return False
        if self._is_vlm_in_flight():
            return False

        frame_copy = frame.copy() if frame is not None else None
        state_copy = state.model_copy(deep=True)
        self._last_vlm_s = max(state.elapsed_seconds, now_s)

        async def _runner() -> None:
            await self._execute_vlm_advise(
                state_copy,
                frame_copy,
                trigger_reason=trigger_reason,
                user_question=user_question,
                now_s=now_s,
            )

        self._vlm_task = asyncio.create_task(_runner())
        self._vlm_task.add_done_callback(self._log_task_exception)
        return True

    def _schedule_ptt(
        self,
        wav_bytes: bytes,
        state: GameState,
        frame: np.ndarray | None,
        *,
        now_s: float,
    ) -> bool:
        if self._closed or not wav_bytes or self.stt is None:
            return False
        if self._ptt_task is not None and not self._ptt_task.done():
            return False

        gen = self._match_generation
        frame_copy = frame.copy() if frame is not None else None
        state_copy = state.model_copy(deep=True)

        async def _runner() -> None:
            if self.stt is None or self._closed:
                return
            try:
                transcript = await self.stt.transcribe(
                    wav_bytes,
                    language=self.config.language,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("PTT transcription failed (%s): %s", type(exc).__name__, exc)
                return

            if self._closed or gen != self._match_generation:
                return

            event_elapsed = self._current_match_elapsed(fallback=now_s)
            if self._session_id is not None:
                try:
                    self.store.log_event(
                        self._session_id,
                        event_elapsed,
                        "ptt_transcript",
                        {"transcript": transcript or ""},
                    )
                except Exception as exc:
                    logger.warning("Failed to log ptt_transcript event to SQLite: %s", exc)

            if not transcript:
                return

            live_state = self._last_state if self._last_state is not None else state_copy
            live_frame = self._last_frame if self._last_frame is not None else frame_copy
            await self._execute_vlm_advise(
                live_state,
                live_frame,
                trigger_reason="ptt",
                user_question=transcript,
                now_s=event_elapsed,
            )

        self._ptt_task = asyncio.create_task(_runner())
        self._ptt_task.add_done_callback(self._log_task_exception)
        return True

    async def _speak_alert(self, alert: VoiceAlert) -> None:
        if self._closed:
            return
        text = alert.text_for(self.config.language)
        if not text.strip():
            return

        is_dismissable = not alert.rule_id.startswith("qr:")
        if is_dismissable:
            self._last_dismissable_rule_id = alert.rule_id
            self._speaking_rule_id = alert.rule_id
            self._speaking_alert_dismissed = False

        try:
            await self.tts.speak(text, self.config.language, cacheable=alert.cacheable)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("TTS speak failed (%s): %s", type(exc).__name__, exc)
            return
        finally:
            dismissed_during = is_dismissable and self._speaking_alert_dismissed
            if is_dismissable and self._speaking_rule_id == alert.rule_id:
                self._speaking_rule_id = None
                self._speaking_alert_dismissed = False

        self._alerts_emitted += 1
        self._spoken_texts.append(text)
        self._last_spoken_alert = alert

        if self._session_id is not None:
            try:
                self.store.log_alert(
                    self._session_id,
                    alert,
                    lang=self.config.language,
                    dismissed=dismissed_during,
                )
                self.store.log_event(
                    self._session_id,
                    alert.created_at,
                    "alert_spoken",
                    {
                        "rule_id": alert.rule_id,
                        "priority": int(alert.priority),
                        "text": text,
                        "is_question": alert.is_question,
                    },
                )
            except Exception as exc:
                logger.warning("Failed to persist spoken alert to SQLite: %s", exc)

        self._append_trace(
            {
                "elapsed_s": alert.created_at,
                "event": "alert_spoken",
                "rule_id": alert.rule_id,
                "priority": int(alert.priority),
                "text": text,
            }
        )

    def _build_qr_ack_alert(self, event: QuickResponseEvent, now_s: float) -> VoiceAlert:
        if event.semantic_action == "repeat_clarify" and self._last_question_alert is not None:
            return self._last_question_alert.model_copy(
                update={
                    "rule_id": f"qr:{event.signal_id}:repeat",
                    "priority": AlertPriority.PTT_ANSWER,
                    "created_at": now_s,
                    "cooldown_seconds": 0.0,
                    "is_question": False,
                }
            )
        ack_en, ack_zh = QUICK_RESPONSE_ACKS.get(event.semantic_action, ("Got it.", "收到"))
        return VoiceAlert(
            rule_id=f"qr:{event.signal_id}:{event.semantic_action}",
            priority=AlertPriority.PTT_ANSWER,
            text_en=ack_en,
            text_zh=ack_zh,
            created_at=now_s,
            cooldown_seconds=0.0,
            cacheable=True,
        )

    def _handle_hotkey_events(
        self,
        state: GameState,
        frame: np.ndarray,
        *,
        now_s: float,
        wall_now: float,
        emitted_alerts: list[VoiceAlert],
        pre_drained: list[tuple[str, Any]] | None = None,
    ) -> tuple[GameState, bool]:
        self.hotkey_bridge.set_match_elapsed(now_s)
        self.hotkey_bridge.poll(now_ms=wall_now * 1000.0)

        events_to_process: list[tuple[str, Any]] = list(pre_drained) if pre_drained else []
        while True:
            try:
                events_to_process.append(self._hotkey_queue.get_nowait())
            except queue.Empty:
                break

        did_reset = False
        for kind, payload in events_to_process:
            if kind == "reset":
                self._finish_active_session(result="manual_reset")
                self.tracker.reset()
                self._reset_match_state()
                emitted_alerts.clear()
                did_reset = True
                now_s = 0.0
                state = state.model_copy(
                    update={
                        "elapsed_seconds": 0.0,
                        "is_paused": False,
                        "opponent_posture": OpponentPosture.UNKNOWN,
                        "enemy_race": None,
                        "camps": self.tracker._copy_camps(),
                    }
                )
                reset_alert = VoiceAlert(
                    rule_id="sys:match_reset",
                    priority=AlertPriority.PTT_ANSWER,
                    text_en="Match reset.",
                    text_zh="已重置对局",
                    created_at=0.0,
                    cooldown_seconds=0.0,
                    cacheable=True,
                )
                if self.speech_queue.enqueue(reset_alert, now=0.0):
                    emitted_alerts.append(reset_alert)
                continue

            if kind == "pause_toggle":
                if (
                    state.in_game
                    or self.tracker.match_start_ts is not None
                    or self.pause_detector.is_paused
                ):
                    self.pause_detector.toggle_manual_pause()
                    state = state.model_copy(update={"is_paused": self.pause_detector.is_paused})
                continue

            if kind == "quick_response" and isinstance(payload, QuickResponseEvent):
                event: QuickResponseEvent = payload
                self._quick_responses_count += 1
                result = apply_quick_response(
                    event,
                    self.tracker,
                    self.reflex,
                    last_alert_rule_id=self._last_dismissable_rule_id,
                    now_s=now_s,
                    mute_duration_s=self.config.quick_response.mute_duration_seconds,
                )

                # Reflect updated posture immediately in current tick's GameState
                state = state.model_copy(
                    update={
                        "opponent_posture": self.tracker.opponent_posture,
                        "enemy_race": self.tracker.enemy_race,
                    }
                )

                posture = result.get("posture")
                if isinstance(posture, OpponentPosture) and self.strategist is not None:
                    self.strategist.add_memory_note(
                        f"Player confirmed opponent posture: {posture.value}"
                    )
                elif event.mode == "awaiting_answer" and self.strategist is not None:
                    self.strategist.add_memory_note(
                        f"Player answered {event.semantic_action} to {event.question_id or 'question'}"
                    )

                muted_rule = result.get("muted_rule")
                if (
                    event.semantic_action == "dismiss_mute"
                    and isinstance(muted_rule, str)
                    and muted_rule
                    and muted_rule == self._speaking_rule_id
                ):
                    self._speaking_alert_dismissed = True

                if self._session_id is not None:
                    self.store.log_event(
                        self._session_id,
                        now_s,
                        "quick_response",
                        {
                            "signal_id": event.signal_id,
                            "key": event.key,
                            "mode": event.mode,
                            "semantic_action": event.semantic_action,
                            "question_id": event.question_id,
                            "posture": posture.value if isinstance(posture, OpponentPosture) else None,
                            "muted_rule": muted_rule,
                        },
                    )
                    if event.semantic_action == "dismiss_mute" and isinstance(muted_rule, str) and muted_rule:
                        self.store.mark_alert_dismissed(self._session_id, muted_rule)

                ack_alert = self._build_qr_ack_alert(event, now_s)
                if self.speech_queue.enqueue(ack_alert, now=now_s):
                    emitted_alerts.append(ack_alert)

                if bool(result.get("trigger_vlm")):
                    trigger_reason: TriggerReason = (
                        "quick_scout" if event.signal_id == "QR_A" else "quick_strategy"
                    )
                    self._schedule_vlm(
                        state,
                        frame,
                        trigger_reason=trigger_reason,
                        now_s=now_s,
                    )

            elif kind == "scout":
                if self._session_id is not None:
                    self.store.log_event(self._session_id, now_s, "manual_scout", {})
                self._schedule_vlm(
                    state,
                    frame,
                    trigger_reason="quick_scout",
                    now_s=now_s,
                )

            elif kind == "ptt_start":
                started = self.mic_recorder.start()
                if self._session_id is not None:
                    self.store.log_event(
                        self._session_id,
                        now_s,
                        "ptt_start",
                        {"started": started},
                    )

            elif kind == "ptt_stop":
                wav_bytes = self.mic_recorder.stop()
                if self._session_id is not None:
                    self.store.log_event(
                        self._session_id,
                        now_s,
                        "ptt_stop",
                        {"has_audio": bool(wav_bytes)},
                    )
                if wav_bytes:
                    self._schedule_ptt(wav_bytes, state, frame, now_s=now_s)

        return state, did_reset

    async def process_frame(
        self,
        frame: np.ndarray,
        *,
        elapsed_s: float | None = None,
        await_tts: bool = True,
    ) -> list[VoiceAlert]:
        """Run one full perception -> tracking -> hotkeys -> reflex -> VLM -> TTS tick."""
        wall_now = float(elapsed_s) if elapsed_s is not None else float(self._clock())
        if not math.isfinite(wall_now):
            raise ValueError(f"Timestamp must be finite, got {wall_now}")
        self._last_wall_now = wall_now

        # 1. Tier 1 local CV perception
        hud_result = self.hud_parser.parse(frame)

        if "minimap" in self.hud_profile.rois:
            minimap_crop = self.hud_profile.crop(frame, "minimap")
        else:
            minimap_crop = np.empty((0, 0, 3), dtype=np.uint8)

        viewport_crop = (
            self.hud_profile.crop(frame, "viewport")
            if "viewport" in self.hud_profile.rois
            else frame
        )
        if self.tracker.match_start_ts is not None:
            elapsed_hint = self.tracker.preview_elapsed(wall_now)
        elif elapsed_s is not None:
            elapsed_hint = max(0.0, float(elapsed_s))
        else:
            elapsed_hint = 0.0

        # Apply any queued manual pause toggles before running PauseDetector on this frame
        deferred_hotkeys: list[tuple[str, Any]] = []
        while True:
            try:
                ev_kind, ev_payload = self._hotkey_queue.get_nowait()
            except queue.Empty:
                break
            if ev_kind == "pause_toggle":
                if (
                    hud_result.state.in_game
                    or self.tracker.match_start_ts is not None
                    or self.pause_detector.is_paused
                ):
                    self.pause_detector.toggle_manual_pause()
            else:
                deferred_hotkeys.append((ev_kind, ev_payload))

        has_pending_reset = any(ev_kind == "reset" for ev_kind, _ in deferred_hotkeys)

        pause_obs = self.pause_detector.update(
            viewport_crop,
            minimap_crop,
            now=wall_now,
            in_game=hud_result.state.in_game,
            elapsed_seconds=elapsed_hint,
            gold=hud_result.state.gold,
            lumber=hud_result.state.lumber,
            food_used=hud_result.state.food_used,
        )

        # Early automatic per-match map detection before MinimapWatcher.analyze() so confirmed
        # red creep camps are masked immediately and never trigger false base_under_attack / auto_scout.
        newly_detected_map: MapCreepProfile | None = None
        if (
            not has_pending_reset
            and self._pinned_map_profile is None
            and self.map_profile is None
            and self.map_detector is not None
            and hud_result.state.in_game
            and not pause_obs.is_paused
        ):
            detected_map = self.map_detector.observe(minimap_crop, elapsed_seconds=elapsed_hint)
            if detected_map is not None:
                self.map_profile = detected_map
                self.minimap_watcher.set_map_profile(detected_map)
                self.tracker.set_map_profile(detected_map)
                newly_detected_map = detected_map
                self._pending_map_detected_event = (
                    detected_map.map_name,
                    len(detected_map.camps),
                    round(self.map_detector.last_score, 4),
                )
                logger.info("Auto-detected map: %s", detected_map.map_name)

        minimap_analysis = self.minimap_watcher.analyze(minimap_crop)

        # During the brief initial confirmation window (observation_count < confirm_frames),
        # suppress unverified enemy_blip events (e.g. SW red creep camp dots) while keeping
        # attack_ping and camera_quadrant intact. Unknown maps resume normal blips immediately after.
        suppress_unverified_enemy_blips = (
            self._pinned_map_profile is None
            and self.map_profile is None
            and self.map_detector is not None
            and bool(self.map_detector.profiles)
            and self.map_detector.observation_count < self.map_detector.confirm_frames
            and elapsed_hint <= self.map_detector.max_elapsed_seconds
        )
        if suppress_unverified_enemy_blips and minimap_analysis.events:
            minimap_analysis = minimap_analysis.model_copy(
                update={
                    "events": [ev for ev in minimap_analysis.events if ev.kind != "enemy_blip"],
                }
            )

        activity_obs = self.activity_classifier.classify(
            viewport_crop,
            minimap_analysis,
            elapsed_seconds=elapsed_hint,
            now=wall_now,
        )

        raw_state = hud_result.state.model_copy(
            update={
                "player_race": self.tracker.player_race,
                "activity": activity_obs.activity,
                "camera_quadrant": minimap_analysis.camera_quadrant,
                "minimap_events": list(minimap_analysis.events),
                "viewport_enemy_spotted": activity_obs.viewport_enemy_spotted,
            }
        )
        smoothed_state = self.smoother.update(raw_state)

        # In simulated elapsed_s mode, anchor match_start_ts at 0.0 so elapsed_seconds == elapsed_s
        if elapsed_s is not None and smoothed_state.in_game and self.tracker.match_start_ts is None:
            self.tracker.match_start_ts = 0.0

        prev_reset_count = self.tracker.reset_count
        prev_enemy_race = self.tracker.enemy_race
        prev_match_elapsed = self._last_match_elapsed
        state = self.tracker.update(
            smoothed_state,
            now=wall_now,
            minimap_analysis=minimap_analysis,
            is_paused=pause_obs.is_paused,
            pause_backdate_seconds=pause_obs.backdate_seconds if pause_obs.just_paused else 0.0,
            day_night_phase=hud_result.day_night_phase,
        )

        self._frames_processed += 1
        self._last_frame = frame
        self._last_state = state

        # Match lifecycle transitions & SQLite session management
        auto_reset = self.tracker.reset_count != prev_reset_count
        if auto_reset:
            self._finish_active_session(result="ended", enemy_race=prev_enemy_race)
            self._reset_match_state()
            state = state.model_copy(update={"camps": self.tracker._copy_camps()})
            self._last_state = state
            newly_detected_map = None

        if self._session_id is None and state.in_game:
            self._ensure_session()

        now_s = (
            state.elapsed_seconds
            if state.in_game
            else (max(0.0, float(elapsed_s)) if elapsed_s is not None else self.tracker.elapsed_seconds)
        )
        # Rebase SpeechQueue, ReflexEngine mute timers, and periodic VLM watermark if the match
        # clock stepped backward (day/night anti-drift snap or visual freeze backdate) so alerts
        # are never blacked out by a stale monotonic SpeechQueue watermark.
        if not auto_reset and now_s < prev_match_elapsed:
            clock_delta = now_s - prev_match_elapsed
            self.speech_queue.rebase_clock(now_s)
            self.reflex.rebase_clock(clock_delta)
            if self._last_vlm_s is not None:
                self._last_vlm_s = max(0.0, self._last_vlm_s + clock_delta)

        self._last_match_elapsed = now_s

        # If an opening-signature auto-reset started a new match in-game, feed this first
        # frame of the new match to MapDetector immediately so Match 2 starts its streak cleanly.
        if (
            auto_reset
            and not has_pending_reset
            and self._pinned_map_profile is None
            and self.map_profile is None
            and self.map_detector is not None
            and state.in_game
            and not state.is_paused
        ):
            detected_after_reset = self.map_detector.observe(minimap_crop, elapsed_seconds=now_s)
            if detected_after_reset is not None:
                self.map_profile = detected_after_reset
                self.minimap_watcher.set_map_profile(detected_after_reset)
                self.tracker.set_map_profile(detected_after_reset)
                state = state.model_copy(update={"camps": self.tracker._copy_camps()})
                self._last_state = state
                newly_detected_map = detected_after_reset
                self._pending_map_detected_event = (
                    detected_after_reset.map_name,
                    len(detected_after_reset.camps),
                    round(self.map_detector.last_score, 4),
                )
                logger.info("Auto-detected map: %s", detected_after_reset.map_name)

        if newly_detected_map is not None:
            self._last_camp_statuses = {cid: camp.status for cid, camp in state.camps.items()}

        if self._pending_map_detected_event is not None and self._session_id is not None:
            det_name, det_count, det_score = self._pending_map_detected_event
            self._pending_map_detected_event = None
            try:
                self.store.update_session_map(self._session_id, det_name)
                self.store.log_event(
                    self._session_id,
                    now_s,
                    "map_detected",
                    {
                        "map_name": det_name,
                        "camp_count": det_count,
                        "score": det_score,
                    },
                )
            except Exception as exc:
                logger.warning("Failed to persist detected map to SQLite: %s", exc)

        # 2. Persist newly cleared creep camps and status transitions
        if not auto_reset and self._session_id is not None and state.camps:
            for camp_id, camp in state.camps.items():
                prev_status = self._last_camp_statuses.get(camp_id)
                if prev_status != camp.status:
                    if camp.status in (CampStatus.CLEARED_BY_ME, CampStatus.CLEARED_BY_ENEMY):
                        self.store.upsert_camp(self._session_id, camp)
                        self.store.log_event(
                            self._session_id,
                            now_s,
                            "camp_cleared",
                            {
                                "camp_id": camp.camp_id,
                                "tier": camp.tier,
                                "quadrant": camp.quadrant,
                                "status": camp.status.value,
                            },
                        )
                    elif prev_status is not None:
                        self.store.upsert_camp(self._session_id, camp)
                self._last_camp_statuses[camp_id] = camp.status

        emitted_alerts: list[VoiceAlert] = []
        if self._pending_vlm_alerts:
            emitted_alerts.extend(self._pending_vlm_alerts)
            self._pending_vlm_alerts.clear()

        # 3. Drain queued hotkey / Quick-Response / PTT / Reset events
        state, manual_reset = self._handle_hotkey_events(
            state,
            frame,
            now_s=now_s,
            wall_now=wall_now,
            emitted_alerts=emitted_alerts,
            pre_drained=deferred_hotkeys,
        )
        did_reset = auto_reset or manual_reset
        if manual_reset:
            now_s = 0.0
            self._last_match_elapsed = 0.0
        self._last_state = state

        # 4. Tier 1 deterministic ReflexEngine (suppressed while paused or immediately after reset)
        if not did_reset and not state.is_paused:
            reflex_alerts = self.reflex.evaluate(state, now=now_s)
            for alert in reflex_alerts:
                if self.speech_queue.enqueue(alert, now=now_s):
                    emitted_alerts.append(alert)
                    if alert.is_question:
                        self._open_question_window(
                            alert.question_id or alert.rule_id,
                            default_assumption=alert.default_assumption or "standard",
                        )
                        self._last_question_alert = alert

        # 5. Tier 2 Auto-Scout & Periodic VLM triggers (non-blocking; suppressed while paused)
        if (
            not did_reset
            and not state.is_paused
            and self.vlm_enabled
            and self.strategist is not None
            and state.in_game
            and not self._is_vlm_in_flight()
        ):
            if activity_obs.should_auto_scout:
                self._schedule_vlm(
                    state,
                    frame,
                    trigger_reason="auto_scout",
                    now_s=now_s,
                )
            elif (
                state.elapsed_seconds >= self.config.vlm.min_match_seconds_for_periodic
                and (
                    self._last_vlm_s is None
                    or (state.elapsed_seconds - self._last_vlm_s)
                    >= self.config.vlm.periodic_interval_seconds
                )
            ):
                self._schedule_vlm(
                    state,
                    frame,
                    trigger_reason="periodic",
                    now_s=now_s,
                )

        # 6. Drain next ready alert from SpeechQueue and speak via TTS
        if await_tts:
            next_alert = self.speech_queue.pop_next(now=now_s)
            if next_alert is not None:
                await self._speak_alert(next_alert)
        else:
            if self._tts_task is None or self._tts_task.done():
                next_alert = self.speech_queue.pop_next(now=now_s)
                if next_alert is not None:
                    self._tts_task = asyncio.create_task(self._speak_alert(next_alert))
                    self._tts_task.add_done_callback(self._log_task_exception)

        return emitted_alerts

    async def _drain_background_tasks(self, *, drain_speech: bool = True) -> None:
        while True:
            pending = [
                task
                for task in (self._vlm_task, self._ptt_task, self._tts_task)
                if task is not None and not task.done()
            ]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

        if drain_speech:
            now_s = self._current_match_elapsed()
            while True:
                alert = self.speech_queue.pop_next(now=now_s)
                if alert is None:
                    break
                await self._speak_alert(alert)

    async def run_until_eof(
        self,
        *,
        step_seconds: float | None = None,
        drain_background: bool = True,
    ) -> dict[str, object]:
        """Deterministic offline runner over a finite FrameSource (images/video)."""
        if self.frame_source is None:
            raise ValueError("frame_source must be provided for run_until_eof()")

        dt = (
            float(step_seconds)
            if step_seconds is not None
            else (1.0 / float(self.config.capture.fps))
        )
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"step_seconds must be finite and > 0, got {dt}")

        sim_elapsed = 0.0
        while True:
            frame = self.frame_source.grab()
            if frame is None:
                break
            await self.process_frame(frame, elapsed_s=sim_elapsed, await_tts=True)
            sim_elapsed += dt

        if drain_background:
            await self._drain_background_tasks(drain_speech=True)

        self._finish_active_session(result="completed")
        return self.summary.to_dict()

    async def _sleep_or_stop(
        self,
        delay: float,
        stop_event: asyncio.Event | None,
    ) -> None:
        if delay <= 0.0:
            return
        if self._sleep is not None:
            await self._sleep(delay)
            return
        if stop_event is None:
            await asyncio.sleep(delay)
            return
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
        except TimeoutError:
            return

    def _drain_idle_hotkey_events(self, *, wall_now: float) -> None:
        self.hotkey_bridge.poll(now_ms=wall_now * 1000.0)
        while True:
            try:
                kind, _payload = self._hotkey_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "ptt_stop":
                try:
                    self.mic_recorder.stop()
                except Exception as exc:
                    logger.debug("Ignoring error stopping mic_recorder during idle: %s", exc)
            elif kind == "reset":
                self._finish_active_session(result="manual_reset")
                self.tracker.reset()
                self._reset_match_state()
            elif kind == "pause_toggle":
                if self.tracker.match_start_ts is not None or self.pause_detector.is_paused:
                    self.pause_detector.toggle_manual_pause()

    async def run_live(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        max_iterations: int | None = None,
        idle_poll_hz: float = 0.5,
    ) -> dict[str, object]:
        """Live desktop coaching loop with active/idle polling and clean teardown."""
        if not math.isfinite(idle_poll_hz) or idle_poll_hz <= 0.0:
            raise ValueError(f"idle_poll_hz must be finite and > 0, got {idle_poll_hz}")

        if self.frame_source is None:
            self.frame_source = WindowsScreenFrameSource(
                window_title_keywords=self.config.capture.window_title_keywords,
                enable_dpi=True,
            )

        if isinstance(self.frame_source, WindowsScreenFrameSource):
            enable_windows_dpi_awareness()

        if self._enable_hotkeys and self.hotkey_listener is None:
            self.hotkey_listener = GlobalHotkeyListener(self.hotkey_bridge)

        if self.hotkey_listener is not None:
            self.hotkey_listener.start()

        active_interval = 1.0 / float(self.config.capture.fps)
        idle_interval = 1.0 / float(idle_poll_hz)
        iterations = 0

        try:
            while not (stop_event is not None and stop_event.is_set()):
                if max_iterations is not None and iterations >= max_iterations:
                    break
                iterations += 1

                tick_start = float(self._clock())
                frame = self.frame_source.grab()

                if frame is None:
                    self.tracker.notify_capture_gap()
                    self.pause_detector.notify_capture_gap()
                    self._drain_idle_hotkey_events(wall_now=tick_start)
                    if max_iterations is not None and iterations >= max_iterations:
                        break
                    await self._sleep_or_stop(idle_interval, stop_event)
                    continue

                await self.process_frame(frame, await_tts=False)
                if max_iterations is not None and iterations >= max_iterations:
                    break
                elapsed_tick = max(0.0, float(self._clock()) - tick_start)
                remaining = max(0.0, active_interval - elapsed_tick)
                await self._sleep_or_stop(remaining, stop_event)
            # Allow any already-ready single-flight TTS task to finish before teardown
            await asyncio.sleep(0)
        except KeyboardInterrupt:
            logger.info("Live coach loop interrupted; shutting down cleanly")
        except asyncio.CancelledError:
            logger.info("Live coach loop cancelled; shutting down cleanly")
            raise
        finally:
            await self.aclose()

        return self.summary.to_dict()

    async def aclose(self) -> None:
        """Idempotently cancel pending tasks, finish active session, and release all resources."""
        if self._closed:
            return
        self._closed = True

        # 1. Cancel and await pending background tasks cleanly
        tasks = [
            task
            for task in (self._vlm_task, self._ptt_task, self._tts_task)
            if task is not None
        ]
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._vlm_task = None
        self._ptt_task = None
        self._tts_task = None

        # 2. Stop hotkey listener & microphone recorder
        if self.hotkey_listener is not None:
            try:
                self.hotkey_listener.stop()
            except Exception as exc:
                logger.debug("Ignoring error stopping hotkey_listener: %s", exc)

        if self.mic_recorder is not None:
            try:
                self.mic_recorder.close()
            except Exception as exc:
                logger.debug("Ignoring error closing mic_recorder: %s", exc)

        # 3. Finish active SQLite session before closing store
        self._finish_active_session(result="closed")

        # 4. Close frame source, async HTTP clients, TTS, and store
        if self.frame_source is not None:
            try:
                self.frame_source.close()
            except Exception as exc:
                logger.debug("Ignoring error closing frame_source: %s", exc)

        if self.strategist is not None:
            try:
                await self.strategist.aclose()
            except Exception as exc:
                logger.debug("Ignoring error closing strategist: %s", exc)

        if self.stt is not None:
            try:
                await self.stt.aclose()
            except Exception as exc:
                logger.debug("Ignoring error closing stt: %s", exc)

        if self.tts is not None:
            try:
                self.tts.close()
            except Exception as exc:
                logger.debug("Ignoring error closing tts: %s", exc)

        if self.store is not None:
            try:
                self.store.close()
            except Exception as exc:
                logger.debug("Ignoring error closing store: %s", exc)
