from __future__ import annotations

import base64
import json
import logging
import math
import re
from collections import deque
from collections.abc import Iterator
from typing import Any, Literal

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from war3_solo_coach.config import VLMConfig
from war3_solo_coach.state.knowledge import ExternalReferenceLoader, KnowledgeBase
from war3_solo_coach.state.models import (
    ActivityState,
    AlertPriority,
    CampStatus,
    GameState,
    OpponentPosture,
    VoiceAlert,
)
from war3_solo_coach.state.playbook import RacePlaybook

logger = logging.getLogger(__name__)

TriggerReason = Literal["auto_scout", "periodic", "quick_scout", "quick_strategy", "ptt"]
EnemyRace = Literal["undead", "night_elf", "orc", "human"]

_VALID_ENEMY_RACES: frozenset[str] = frozenset({"undead", "night_elf", "orc", "human"})
_VALID_PRIORITIES: frozenset[str] = frozenset({"low", "normal", "high"})
_VALID_POSTURES: dict[str, OpponentPosture] = {posture.value: posture for posture in OpponentPosture}
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_THINKING_BLOCK_TYPES: frozenset[str] = frozenset({"thinking", "thought", "reasoning"})
_TEXT_BLOCK_TYPES: frozenset[str] = frozenset({"text", "output_text"})
_MAX_MEMORY_NOTE_CHARS = 160


class StrategistOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speak: bool = False
    priority: Literal["low", "normal", "high"] = "normal"
    text: str = ""
    enemy_race: EnemyRace | None = None
    opponent_posture: OpponentPosture | None = None
    is_question: bool = False
    default_assumption: str | None = None
    memory_note: str | None = None


_RECOGNIZED_OUTPUT_FIELDS: frozenset[str] = frozenset(StrategistOutput.model_fields.keys())


def _make_async_client(timeout: float) -> httpx.AsyncClient:
    try:
        return httpx.AsyncClient(timeout=timeout)
    except ImportError as exc:
        if "socksio" in str(exc).lower():
            logger.debug("socksio not installed; creating httpx.AsyncClient with trust_env=False")
            return httpx.AsyncClient(timeout=timeout, trust_env=False)
        raise


def encode_frame_jpeg_b64(
    frame_bgr: np.ndarray,
    *,
    max_width: int = 768,
    quality: int = 70,
) -> str:
    """Resize (if wider than max_width) and JPEG-encode a uint8 BGR/BGRA frame to base64 ASCII."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("frame_bgr must be a non-empty numpy ndarray")
    if frame_bgr.dtype != np.uint8:
        raise ValueError(f"frame_bgr must have dtype uint8, got {frame_bgr.dtype}")
    if (
        frame_bgr.ndim != 3
        or frame_bgr.shape[0] <= 0
        or frame_bgr.shape[1] <= 0
        or frame_bgr.shape[2] not in (3, 4)
    ):
        raise ValueError(
            f"frame_bgr must be a 3- or 4-channel HxWxC uint8 image array, got shape {frame_bgr.shape}"
        )
    if max_width <= 0:
        raise ValueError(f"max_width must be > 0, got {max_width}")
    if not (1 <= quality <= 100):
        raise ValueError(f"quality must be in [1, 100], got {quality}")

    try:
        if frame_bgr.shape[2] == 4:
            img = cv2.cvtColor(np.ascontiguousarray(frame_bgr), cv2.COLOR_BGRA2BGR)
        else:
            img = np.ascontiguousarray(frame_bgr)

        height, width = img.shape[:2]
        if width > max_width:
            scale = max_width / float(width)
            new_height = max(1, int(round(height * scale)))
            img = cv2.resize(img, (max_width, new_height), interpolation=cv2.INTER_AREA)

        ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    except cv2.error as exc:
        raise ValueError(f"OpenCV JPEG encoding failed: {exc}") from exc

    if not ok or encoded.size == 0:
        raise ValueError("cv2.imencode failed to encode frame as JPEG")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _normalize_token(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def _iter_json_dicts(raw_content: str) -> Iterator[dict[str, Any]]:
    text = raw_content.strip()
    if not text:
        return

    candidates: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(text):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    candidates.append(text)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                yield parsed
                continue
        except json.JSONDecodeError:
            pass

        pos = 0
        while True:
            idx = candidate.find("{", pos)
            if idx == -1:
                break
            try:
                parsed, end_idx = decoder.raw_decode(candidate, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(parsed, dict):
                yield parsed
            pos = max(end_idx, idx + 1)


def parse_strategist_json(raw_content: str) -> StrategistOutput | None:
    """Parse and defensively normalize VLM JSON output into StrategistOutput."""
    if not isinstance(raw_content, str):
        return None

    for raw_obj in _iter_json_dicts(raw_content):
        if not (set(raw_obj.keys()) & _RECOGNIZED_OUTPUT_FIELDS):
            continue

        cleaned: dict[str, Any] = dict(raw_obj)

        if cleaned.get("speak") is None:
            cleaned["speak"] = False

        if cleaned.get("is_question") is None:
            cleaned["is_question"] = False

        raw_text = cleaned.get("text")
        if raw_text is None:
            cleaned["text"] = ""
        elif not isinstance(raw_text, str):
            continue

        raw_priority = _normalize_token(cleaned.get("priority"))
        cleaned["priority"] = raw_priority if raw_priority in _VALID_PRIORITIES else "normal"

        raw_race = _normalize_token(cleaned.get("enemy_race"))
        cleaned["enemy_race"] = raw_race if raw_race in _VALID_ENEMY_RACES else None

        raw_posture = cleaned.get("opponent_posture")
        if isinstance(raw_posture, OpponentPosture):
            cleaned["opponent_posture"] = raw_posture
        else:
            posture_key = _normalize_token(raw_posture)
            cleaned["opponent_posture"] = _VALID_POSTURES.get(posture_key)

        for optional_str_field in ("default_assumption", "memory_note"):
            val = cleaned.get(optional_str_field)
            if isinstance(val, str):
                stripped = val.strip()
                cleaned[optional_str_field] = stripped if stripped else None
            else:
                cleaned[optional_str_field] = None

        try:
            return StrategistOutput.model_validate(cleaned)
        except ValidationError:
            continue

    return None


def _extract_choice_content(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            if item.get("thought") is True:
                continue
            block_type = item.get("type")
            if isinstance(block_type, str):
                normalized_type = block_type.strip().lower()
                if normalized_type in _THINKING_BLOCK_TYPES:
                    continue
                if normalized_type not in _TEXT_BLOCK_TYPES:
                    continue
            elif block_type is not None:
                continue
            text_val = item.get("text")
            if isinstance(text_val, str):
                parts.append(text_val)
        return "\n".join(parts) if parts else None
    return None


class StrategistClient:
    """Tier 2 pluggable OpenAI-compatible VLM strategist with rolling match memory."""

    def __init__(
        self,
        vlm_config: VLMConfig,
        playbook: RacePlaybook,
        *,
        language: Literal["en", "zh"] = "en",
        patch: Literal["1.27", "2.0+"] = "1.27",
        knowledge: KnowledgeBase | None = None,
        external_refs: ExternalReferenceLoader | None = None,
        jpeg_max_width: int = 768,
        jpeg_quality: int = 70,
        max_memory_notes: int = 5,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if max_memory_notes < 0:
            raise ValueError(f"max_memory_notes must be >= 0, got {max_memory_notes}")
        if jpeg_max_width <= 0:
            raise ValueError(f"jpeg_max_width must be > 0, got {jpeg_max_width}")
        if not (1 <= jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")

        self.vlm_config = vlm_config
        self.playbook = playbook
        self.language: Literal["en", "zh"] = language
        self.patch: Literal["1.27", "2.0+"] = patch
        self.knowledge = knowledge
        self.external_refs = external_refs
        self.jpeg_max_width = jpeg_max_width
        self.jpeg_quality = jpeg_quality
        self.max_memory_notes = max_memory_notes

        self._memory_notes: deque[str] = deque(maxlen=max_memory_notes)
        self._detected_enemy_race: EnemyRace | None = None
        self._detected_posture: OpponentPosture | None = None
        self._question_counter: int = 0
        self._failure_count: int = 0
        self._generation: int = 0
        self._client: httpx.AsyncClient | None = http_client
        self._owns_client: bool = http_client is None

    @property
    def memory_notes(self) -> tuple[str, ...]:
        return tuple(self._memory_notes)

    @property
    def detected_enemy_race(self) -> str | None:
        return self._detected_enemy_race

    @property
    def detected_posture(self) -> OpponentPosture | None:
        return self._detected_posture

    @property
    def failure_count(self) -> int:
        return self._failure_count

    def add_memory_note(self, note: str) -> None:
        cleaned = " ".join(note.split())
        if not cleaned or self.max_memory_notes == 0:
            return
        if len(cleaned) > _MAX_MEMORY_NOTE_CHARS:
            cleaned = cleaned[:_MAX_MEMORY_NOTE_CHARS].rstrip()
        if cleaned in self._memory_notes:
            self._memory_notes.remove(cleaned)
        self._memory_notes.append(cleaned)

    def reset(self) -> None:
        self._generation += 1
        self._memory_notes.clear()
        self._detected_enemy_race = None
        self._detected_posture = None
        self._question_counter = 0
        self._failure_count = 0

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or (self._owns_client and self._client.is_closed):
            self._client = _make_async_client(self.vlm_config.timeout_seconds)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> StrategistClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _build_system_prompt(self, effective_enemy_race: str | None) -> str:
        length_rule = (
            "Write `text` in concise Simplified Chinese (<= 15 Chinese chars)."
            if self.language == "zh"
            else "Write `text` in concise English (<= 12 English words)."
        )

        sections: list[str] = [
            (
                "You are a real-time Warcraft III 1v1 live voice coach. "
                "Analyze the structured HUD/minimap state and optional screenshot, then output ONLY a single "
                "strict JSON object matching this exact schema (no markdown commentary outside JSON):\n"
                "{\n"
                '  "speak": boolean,\n'
                '  "priority": "low" | "normal" | "high",\n'
                '  "text": string,\n'
                '  "enemy_race": "undead" | "night_elf" | "orc" | "human" | null,\n'
                '  "opponent_posture": "unknown" | "fast_tech" | "early_pressure" | "fast_expand" | "standard" | null,\n'
                '  "is_question": boolean,\n'
                '  "default_assumption": string | null,\n'
                '  "memory_note": string | null\n'
                "}\n"
                f"Rules:\n"
                f"- Active Warcraft III patch: {self.patch}. Strictly follow {self.patch} net upgrade costs, tech prerequisites, unit stats, and neutral shop stock timers (Mercs 02:00, Tavern 02:15, Shredder 05:00, Zeppelin/Sapper 07:20).\n"
                f"- {length_rule} Give one direct judgment + concrete action; never narrate HUD numbers or explain theory.\n"
                "- Trigger discipline:\n"
                "  * `auto_scout` / `quick_scout`: Inspect the screenshot first to identify `enemy_race`, enemy hero/buildings/units, and `opponent_posture`, record a concise `memory_note`, and call out an immediate counter if actionable.\n"
                "  * `quick_strategy`: Player explicitly requested the next macro/tech/upkeep/creep move — set `speak` to true with the highest-leverage next step (use `priority: high` if calling out an urgent retreat/focus during `in_battle`).\n"
                "  * `periodic`: High bar — set `speak` to false unless there is a clear timing, composition pivot, upkeep-break, expansion, or creep-route callout not already covered in `memory_notes`.\n"
                "  * `ptt`: Directly answer `user_question` concisely (`speak`: true).\n"
                "- Grounding: Never invent fog-of-war enemy units/buildings; if unseen in screenshot or `memory_notes`, treat as unknown. Never nag about floating gold at 48-50/50 No Upkeep. Use `recent_weaknesses` to proactively guard recurring mistakes when relevant.\n"
                "- Never interrupt active micro battles (`activity == in_battle`) unless critical (`priority == high`) or answering `trigger_reason == ptt`.\n"
                "- Only set `is_question` to true when calm (not in battle) and a quick yes/no or posture confirmation changes the next move; always include `default_assumption`.\n"
                "- Include a short `memory_note` whenever you observe a durable scouting fact (enemy race, hero, tech timing, expansion, army comp)."
            )
        ]

        if self.knowledge is not None:
            rendered = self.knowledge.render_prompt(
                "live",
                player_race=self.playbook.race,
                patch=self.patch,
            ).strip()
            if rendered:
                sections.append(f"# Domain Knowledge\n\n{rendered}")

        playbook_lines = [
            f"# Active Playbook: {self.playbook.name}",
            self.playbook.strategist_summary.strip(),
        ]
        hint = self.playbook.matchup_hint(effective_enemy_race)
        if hint:
            playbook_lines.append(f"Matchup hint vs {effective_enemy_race}: {hint.strip()}")
        sections.append("\n\n".join(playbook_lines))

        if self.external_refs is not None:
            rendered_refs = self.external_refs.render_for_match(
                effective_enemy_race,
                player_race=self.playbook.race,
            ).strip()
            if rendered_refs:
                sections.append(rendered_refs)

        return "\n\n".join(sections)

    def build_messages(
        self,
        state: GameState,
        frame_bgr: np.ndarray | None = None,
        *,
        trigger_reason: TriggerReason = "periodic",
        user_question: str | None = None,
        recent_weaknesses: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        effective_enemy_race = self._detected_enemy_race or state.enemy_race
        if state.opponent_posture != OpponentPosture.UNKNOWN:
            effective_posture = state.opponent_posture.value
        elif self._detected_posture is not None:
            effective_posture = self._detected_posture.value
        else:
            effective_posture = OpponentPosture.UNKNOWN.value

        camps_cleared = [
            {
                "camp_id": camp.camp_id,
                "tier": camp.tier,
                "quadrant": camp.quadrant,
                "status": camp.status.value,
            }
            for camp in state.camps.values()
            if camp.status in (CampStatus.CLEARED_BY_ME, CampStatus.CLEARED_BY_ENEMY)
        ]
        camps_alive = [
            {
                "camp_id": camp.camp_id,
                "tier": camp.tier,
                "quadrant": camp.quadrant,
            }
            for camp in state.camps.values()
            if camp.status == CampStatus.ALIVE
        ]

        state_summary: dict[str, Any] = {
            "patch": self.patch,
            "elapsed_s": round(state.elapsed_seconds, 1),
            "phase": state.phase,
            "is_night": state.is_night,
            "player_race": state.player_race,
            "enemy_race": effective_enemy_race,
            "opponent_posture": effective_posture,
            "activity": state.activity.value,
            "camera_quadrant": state.camera_quadrant,
            "gold": state.gold,
            "lumber": state.lumber,
            "lumber_rate_per_min": (
                round(state.lumber_rate_per_min, 1)
                if state.lumber_rate_per_min is not None
                else None
            ),
            "food_used": state.food_used,
            "food_max": state.food_max,
            "upkeep": state.upkeep.value,
            "floating_gold_s": round(state.floating_gold_seconds, 1),
            "unspent_food_drops": state.unspent_food_drops,
            "heroes": [
                {
                    "slot": hero.slot,
                    "hp_pct": round(hero.hp_pct, 2),
                    "mana_pct": round(hero.mana_pct, 2),
                    "alive": hero.alive,
                }
                for hero in state.heroes
            ],
            "minimap_events": [
                {"kind": ev.kind, "quadrant": ev.quadrant}
                for ev in state.minimap_events
            ],
            "camps_cleared": camps_cleared,
            "camps_alive": camps_alive,
            "trigger_reason": trigger_reason,
            "user_question": user_question,
            "recent_weaknesses": dict(recent_weaknesses) if recent_weaknesses else {},
            "memory_notes": list(self._memory_notes),
        }

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": json.dumps(state_summary, ensure_ascii=False, separators=(",", ":")),
            }
        ]

        if frame_bgr is not None and frame_bgr.size > 0:
            b64 = encode_frame_jpeg_b64(
                frame_bgr,
                max_width=self.jpeg_max_width,
                quality=self.jpeg_quality,
            )
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        return [
            {"role": "system", "content": self._build_system_prompt(effective_enemy_race)},
            {"role": "user", "content": user_content},
        ]

    async def advise(
        self,
        state: GameState,
        frame_bgr: np.ndarray | None = None,
        *,
        trigger_reason: TriggerReason = "periodic",
        user_question: str | None = None,
        recent_weaknesses: dict[str, int] | None = None,
        now: float = 0.0,
    ) -> VoiceAlert | None:
        cleaned_base_url = self.vlm_config.base_url.strip()
        if not self.vlm_config.enabled or not state.in_game or not cleaned_base_url:
            return None

        gen = self._generation

        try:
            messages = self.build_messages(
                state,
                frame_bgr,
                trigger_reason=trigger_reason,
                user_question=user_question,
                recent_weaknesses=recent_weaknesses,
            )
        except ValueError as exc:
            logger.warning("Strategist skipped call due to invalid frame/input: %s", exc)
            self._failure_count += 1
            return None

        endpoint = f"{cleaned_base_url.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self.vlm_config.resolve_api_key().strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "temperature": 0.2,
            **self.vlm_config.extra_body,
            "model": self.vlm_config.model,
            "messages": messages,
        }

        client = self._get_client()
        try:
            response = await client.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self.vlm_config.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError) as exc:
            if gen != self._generation:
                logger.debug("Discarding stale strategist error after reset")
                return None
            logger.warning("Strategist request failed (%s): %s", type(exc).__name__, exc)
            self._failure_count += 1
            return None

        if gen != self._generation:
            logger.debug("Discarding stale strategist response after reset")
            return None

        raw_content = _extract_choice_content(data)
        if raw_content is None:
            logger.warning("Strategist response missing assistant text content")
            self._failure_count += 1
            return None

        out = parse_strategist_json(raw_content)
        if out is None:
            logger.warning("Strategist returned unparseable VLM JSON content")
            self._failure_count += 1
            return None

        # Always update scouting memory & inferred state, even when speak is False.
        if self._detected_enemy_race is None and out.enemy_race is not None:
            self._detected_enemy_race = out.enemy_race
        if out.opponent_posture is not None and out.opponent_posture != OpponentPosture.UNKNOWN:
            self._detected_posture = out.opponent_posture
        if out.memory_note:
            self.add_memory_note(out.memory_note)

        text = out.text.strip()
        if not out.speak or not text:
            return None

        in_battle = state.activity == ActivityState.IN_BATTLE
        if in_battle and trigger_reason != "ptt" and out.priority != "high":
            return None

        is_q = False if in_battle else out.is_question

        if trigger_reason == "ptt":
            priority = AlertPriority.PTT_ANSWER
        elif out.priority == "high":
            priority = AlertPriority.CRITICAL if in_battle else AlertPriority.MACRO
        elif out.priority == "normal":
            priority = (
                AlertPriority.MACRO
                if trigger_reason in ("auto_scout", "quick_scout")
                else AlertPriority.STRATEGY
            )
        else:
            priority = AlertPriority.STRATEGY

        if is_q:
            self._question_counter += 1
            qid: str | None = f"vlm_q_{self._question_counter}"
            default_assumption = out.default_assumption
        else:
            qid = None
            default_assumption = None

        created_at = max(0.0, float(now)) if math.isfinite(now) else 0.0
        return VoiceAlert(
            rule_id=f"vlm:{trigger_reason}",
            priority=priority,
            text_en=text,
            text_zh=text,
            created_at=created_at,
            cooldown_seconds=0.0 if trigger_reason == "ptt" else 10.0,
            cacheable=False,
            is_question=is_q,
            question_id=qid,
            default_assumption=default_assumption,
        )
