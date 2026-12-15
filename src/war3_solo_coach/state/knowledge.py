from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import stat
from typing import Literal

from pydantic import BaseModel

from war3_solo_coach.config import ExternalReferenceConfig, resolve_resource_path

logger = logging.getLogger(__name__)

_TAGGED_HEADING_RE = re.compile(r"^##\s+\[(prompt|review|meta)\]\s+(.+?)\s*$", re.IGNORECASE)
_UNTAGGED_H2_RE = re.compile(r"^##\s+(?!#)")
_EXTERNAL_TAGGED_H2_RE = re.compile(
    r"^##\s+\[(prompt|review|meta)\](?:\s+(.*?))?\s*$",
    re.IGNORECASE,
)
_EXTERNAL_TAGGED_H3_RE = re.compile(
    r"^###\s+\[(prompt|review|meta)\](?:\s+(.*?))?\s*$",
    re.IGNORECASE,
)
_EXTERNAL_H1_RE = re.compile(r"^#\s+(?!#)")
_EXTERNAL_H2_RE = re.compile(r"^##\s+(?!#)(.+?)\s*$")
_EXTERNAL_H3_RE = re.compile(r"^###\s+(?!#)(.+?)\s*$")
_HORIZONTAL_RULE_RE = re.compile(r"^\s*-{3,}\s*$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

_EXTERNAL_REFERENCES_HEADER = (
    "# Supplemental External References "
    "(Read-Only; Live Coach & Net-Cost Rules Above Take Precedence)"
)
_TRUNCATION_SUFFIX = "\n... [truncated]"

_MATCHUP_RACE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "human": (
        re.compile(r"对人族"),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*hu(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*human(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])nvh(?![a-z0-9_])", re.IGNORECASE),
    ),
    "orc": (
        re.compile(r"对兽族"),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*orc(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])nvo(?![a-z0-9_])", re.IGNORECASE),
    ),
    "undead": (
        re.compile(r"对不死"),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*ud(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*undead(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])nvu(?![a-z0-9_])", re.IGNORECASE),
    ),
    "night_elf": (
        re.compile(r"对暗夜"),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*ne(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])vs\.?\s*night[\s_-]+elf(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])nvn(?![a-z0-9_])", re.IGNORECASE),
    ),
}

_MIRROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"内战"),
    re.compile(
        r"(?<![a-z0-9_])mirror(?!\s+images?(?![a-z0-9_]))(?![a-z0-9_])",
        re.IGNORECASE,
    ),
)

_PLAYER_RACE_HEADING_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "night_elf": (
        re.compile(r"暗夜精灵"),
        re.compile(r"[(（]NE[)）]", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])night[\s_-]+elf(?![a-z0-9_])", re.IGNORECASE),
    ),
    "undead": (
        re.compile(r"不死族"),
        re.compile(r"[(（]UD[)）]", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])undead(?![a-z0-9_])", re.IGNORECASE),
    ),
    "human": (
        re.compile(r"(?<!对)人族"),
        re.compile(r"[(（]HU[)）]", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])human(?![a-z0-9_])", re.IGNORECASE),
    ),
    "orc": (
        re.compile(r"(?<!对)兽族"),
        re.compile(r"[(（]ORC[)）]", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])orc(?![a-z0-9_])", re.IGNORECASE),
    ),
}
_H3_HEADING_RE = re.compile(r"^###\s+(?!#)(.+?)\s*$")
_H4_HEADING_RE = re.compile(r"^####\s+(?!#)(.+?)\s*$")
_TOP_NUMBERED_ITEM_RE = re.compile(r"^\d+\.\s+(.+)$")
_LIVE_ONLY_ITEM_RE = re.compile(r"实时屏幕教练模式|Live\s+Screen-Only", re.IGNORECASE)
_REPLAY_ONLY_ITEM_RE = re.compile(r"录像复盘模式|Replay\s+Review", re.IGNORECASE)
_PATCH_127_ONLY_H4_RE = re.compile(r"1\.27\s*经典")

_TAG_LOOKUP: dict[str, Literal["prompt", "review", "meta"]] = {
    "prompt": "prompt",
    "review": "review",
    "meta": "meta",
}


def _clean_section_body(lines: list[str]) -> str:
    start = 0
    end = len(lines)
    while start < end and (not lines[start].strip() or _HORIZONTAL_RULE_RE.match(lines[start])):
        start += 1
    while end > start and (not lines[end - 1].strip() or _HORIZONTAL_RULE_RE.match(lines[end - 1])):
        end -= 1
    return "\n".join(lines[start:end]).strip()


def _detect_player_race_heading(title: str) -> str | None:
    """Detect whether an H3 subsection belongs exclusively to one player race."""
    if _detect_matchup_races(title):
        return None
    matched: set[str] = set()
    for race, patterns in _PLAYER_RACE_HEADING_PATTERNS.items():
        if any(pattern.search(title) for pattern in patterns):
            matched.add(race)
    return next(iter(matched)) if len(matched) == 1 else None


def _filter_prompt_body(
    body: str,
    *,
    mode: Literal["live", "replay"],
    player_race: str | None = None,
    patch: str | None = None,
) -> str:
    """Prune non-matching mode blocks, other player-race H3 subsections, and non-matching patch H4 blocks."""
    lines = body.lstrip("\ufeff").splitlines()
    out: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    skip_h3 = False
    skip_h4 = False
    skip_numbered_block = False
    saw_blank_in_skipped_block = False
    drop_item_re = _REPLAY_ONLY_ITEM_RE if mode == "live" else _LIVE_ONLY_ITEM_RE
    normalized_patch = patch.strip() if isinstance(patch, str) and patch.strip() else None

    for line in lines:
        if fence_char is not None:
            if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                fence_char = None
                fence_len = 0
            if not (skip_h3 or skip_h4 or skip_numbered_block):
                out.append(line)
            continue

        # End a skipped top-level numbered block before checking for unindented fences or paragraphs.
        if skip_numbered_block and line.strip() and not line.startswith((" ", "\t")):
            skip_numbered_block = False
            if saw_blank_in_skipped_block and out and out[-1].strip():
                out.append("")
            saw_blank_in_skipped_block = False

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker, info = fence_match.group(1), fence_match.group(2)
            if marker[0] != "`" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                if not (skip_h3 or skip_h4 or skip_numbered_block):
                    out.append(line)
                continue

        h3_match = _H3_HEADING_RE.match(line)
        if h3_match:
            skip_numbered_block = False
            saw_blank_in_skipped_block = False
            skip_h4 = False
            heading_race = _detect_player_race_heading(h3_match.group(1))
            skip_h3 = bool(player_race and heading_race and heading_race != player_race)
            if not skip_h3:
                out.append(line)
            continue

        h4_match = _H4_HEADING_RE.match(line)
        if h4_match:
            skip_numbered_block = False
            saw_blank_in_skipped_block = False
            skip_h4 = bool(
                normalized_patch is not None
                and normalized_patch != "1.27"
                and _PATCH_127_ONLY_H4_RE.search(h4_match.group(1))
            )
            if not (skip_h3 or skip_h4):
                out.append(line)
            continue

        if not (skip_h3 or skip_h4):
            num_match = _TOP_NUMBERED_ITEM_RE.match(line)
            if num_match:
                skip_numbered_block = bool(drop_item_re.search(num_match.group(1)))
                saw_blank_in_skipped_block = False
                if not skip_numbered_block:
                    out.append(line)
                continue

            if skip_numbered_block:
                if not line.strip():
                    saw_blank_in_skipped_block = True
                continue

            out.append(line)

    return _clean_section_body(out)


class KnowledgeSection(BaseModel):
    tag: Literal["prompt", "review", "meta"]
    title: str
    body: str


class KnowledgeBase(BaseModel):
    path: str
    sections: list[KnowledgeSection]

    def prompt_sections(self) -> list[KnowledgeSection]:
        return [section for section in self.sections if section.tag == "prompt"]

    def review_sections(self) -> list[KnowledgeSection]:
        return [section for section in self.sections if section.tag in ("review", "meta")]

    def render_prompt(
        self,
        mode: Literal["live", "replay"] = "live",
        *,
        player_race: str | None = None,
        patch: str | None = None,
    ) -> str:
        if mode not in ("live", "replay"):
            raise ValueError(f"Unsupported prompt mode: {mode}")
        normalized_player_race = _normalize_race(player_race)
        blocks: list[str] = []
        for section in self.prompt_sections():
            filtered_body = _filter_prompt_body(
                section.body,
                mode=mode,
                player_race=normalized_player_race,
                patch=patch,
            )
            if filtered_body:
                blocks.append(f"## {section.title}\n\n{filtered_body}")
        return "\n\n".join(blocks)

    def section_by_title(self, needle: str) -> KnowledgeSection | None:
        query = needle.lower()
        for section in self.sections:
            if query in section.title.lower():
                return section
        return None


def load_knowledge(path: str | Path = "knowledge/war3-solo-coach.md") -> KnowledgeBase:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Knowledge file does not exist: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8-sig")
    sections: list[KnowledgeSection] = []
    current_tag: Literal["prompt", "review", "meta"] | None = None
    current_title: str | None = None
    current_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    def _flush() -> None:
        if current_tag is not None and current_title is not None:
            sections.append(
                KnowledgeSection(
                    tag=current_tag,
                    title=current_title,
                    body=_clean_section_body(current_lines),
                )
            )

    for line in raw_text.splitlines():
        if fence_char is not None:
            if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                fence_char = None
                fence_len = 0
            if current_tag is not None:
                current_lines.append(line)
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker, info = fence_match.group(1), fence_match.group(2)
            if marker[0] != "`" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                if current_tag is not None:
                    current_lines.append(line)
                continue

        match = _TAGGED_HEADING_RE.match(line)
        if match:
            _flush()
            current_tag = _TAG_LOOKUP[match.group(1).lower()]
            current_title = match.group(2).strip()
            current_lines = []
        elif _UNTAGGED_H2_RE.match(line):
            _flush()
            current_tag = None
            current_title = None
            current_lines = []
        elif current_tag is not None:
            current_lines.append(line)

    _flush()

    if not any(section.tag == "prompt" and section.body.strip() for section in sections):
        raise ValueError(f"Knowledge file has no non-empty [prompt] sections: {file_path}")

    return KnowledgeBase(path=str(file_path), sections=sections)


class ExternalMarkdownSection(BaseModel):
    level: Literal[2, 3]
    title: str
    parent_title: str | None = None
    body: str = ""


@dataclass(frozen=True)
class _CachedExternalReference:
    resolved_path: Path
    st_mtime_ns: int
    st_size: int
    sections: tuple[ExternalMarkdownSection, ...]


def _normalize_race(race: str | None) -> str | None:
    if not race:
        return None
    normalized = re.sub(r"[\s\-]+", "_", race.strip().lower())
    return normalized if normalized in _MATCHUP_RACE_PATTERNS else None


def _detect_matchup_races(text: str, *, player_race: str | None = None) -> set[str]:
    if not text:
        return set()
    races: set[str] = set()
    for race, patterns in _MATCHUP_RACE_PATTERNS.items():
        if any(pattern.search(text) for pattern in patterns):
            races.add(race)
    if not races and player_race is not None and any(pattern.search(text) for pattern in _MIRROR_PATTERNS):
        races.add(player_race)
    return races


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATION_SUFFIX):
        return text[:max_chars]
    budget = max_chars - len(_TRUNCATION_SUFFIX)
    candidate = text[:budget]
    nl_idx = candidate.rfind("\n")
    if nl_idx > 0 and candidate[:nl_idx].strip():
        candidate = candidate[:nl_idx]
    candidate = candidate.rstrip()
    return f"{candidate}{_TRUNCATION_SUFFIX}"


def parse_external_markdown(raw_text: str) -> list[ExternalMarkdownSection]:
    """Parse external Markdown into ##/### sections, ignoring code fences and [review]/[meta]."""
    raw_text = raw_text.lstrip("\ufeff")
    sections: list[ExternalMarkdownSection] = []
    current_level: Literal[2, 3] | None = None
    current_title: str | None = None
    current_tag: Literal["prompt", "review", "meta"] | None = None
    current_h2_title: str | None = None
    current_h2_tag: Literal["prompt", "review", "meta"] | None = None
    current_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    def _flush() -> None:
        if current_level is None or not current_title:
            return
        if current_tag in ("review", "meta"):
            return
        if current_level == 3 and current_h2_tag in ("review", "meta"):
            return
        sections.append(
            ExternalMarkdownSection(
                level=current_level,
                title=current_title,
                parent_title=current_h2_title if current_level == 3 else None,
                body=_clean_section_body(current_lines),
            )
        )

    for line in raw_text.splitlines():
        if fence_char is not None:
            if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                fence_char = None
                fence_len = 0
            if current_level is not None:
                current_lines.append(line)
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker, info = fence_match.group(1), fence_match.group(2)
            if marker[0] != "`" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                if current_level is not None:
                    current_lines.append(line)
                continue

        if _EXTERNAL_H1_RE.match(line):
            _flush()
            current_level = None
            current_title = None
            current_tag = None
            current_h2_title = None
            current_h2_tag = None
            current_lines = []
            continue

        h2_match = _EXTERNAL_H2_RE.match(line)
        if h2_match:
            _flush()
            tagged_h2 = _EXTERNAL_TAGGED_H2_RE.match(line)
            if tagged_h2:
                tag = _TAG_LOOKUP[tagged_h2.group(1).lower()]
                title = (tagged_h2.group(2) or "").strip()
            else:
                tag = None
                title = h2_match.group(1).strip()
            current_level = 2
            current_title = title
            current_tag = tag
            current_h2_title = title if title else None
            current_h2_tag = tag
            current_lines = []
            continue

        h3_match = _EXTERNAL_H3_RE.match(line)
        if h3_match:
            _flush()
            tagged_h3 = _EXTERNAL_TAGGED_H3_RE.match(line)
            if tagged_h3:
                tag = _TAG_LOOKUP[tagged_h3.group(1).lower()]
                title = (tagged_h3.group(2) or "").strip()
            else:
                tag = None
                title = h3_match.group(1).strip()
            current_level = 3
            current_title = title
            current_tag = tag
            current_lines = []
            continue

        if current_level is not None:
            current_lines.append(line)

    _flush()
    return sections


class ExternalReferenceLoader:
    """Dynamically loads external Markdown references with mtime hot-reload, filtering, and matchup pruning."""

    def __init__(
        self,
        references: Sequence[ExternalReferenceConfig],
        *,
        base_dir: Path | None = None,
    ) -> None:
        self.references: tuple[ExternalReferenceConfig, ...] = tuple(references)
        self.base_dir: Path | None = Path(base_dir).expanduser() if base_dir is not None else None
        self._resolved_paths: tuple[Path, ...] = tuple(
            resolve_resource_path(ref.path, base_dir=self.base_dir) for ref in self.references
        )
        self._cache: dict[int, _CachedExternalReference] = {}
        self._warned_paths: set[Path] = set()

    @property
    def resolved_paths(self) -> tuple[Path, ...]:
        return self._resolved_paths

    def _warn_once(self, path: Path, reason: str) -> None:
        if path not in self._warned_paths:
            logger.warning("Skipping external reference %s: %s", path, reason)
            self._warned_paths.add(path)

    def _load_sections(self, index: int) -> tuple[ExternalMarkdownSection, ...] | None:
        resolved_path = self._resolved_paths[index]
        try:
            st = resolved_path.stat()
        except OSError as exc:
            self._cache.pop(index, None)
            self._warn_once(resolved_path, exc.strerror or str(exc))
            return None

        if not stat.S_ISREG(st.st_mode):
            self._cache.pop(index, None)
            self._warn_once(resolved_path, "path is not a regular file")
            return None

        cached = self._cache.get(index)
        if (
            cached is not None
            and cached.resolved_path == resolved_path
            and cached.st_mtime_ns == st.st_mtime_ns
            and cached.st_size == st.st_size
        ):
            return cached.sections

        try:
            raw_text = resolved_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            self._cache.pop(index, None)
            self._warn_once(resolved_path, f"{type(exc).__name__}: {exc}")
            return None

        parsed = tuple(parse_external_markdown(raw_text))
        self._cache[index] = _CachedExternalReference(
            resolved_path=resolved_path,
            st_mtime_ns=st.st_mtime_ns,
            st_size=st.st_size,
            sections=parsed,
        )
        self._warned_paths.discard(resolved_path)
        return parsed

    @staticmethod
    def _filter_and_render(
        ref: ExternalReferenceConfig,
        sections: Sequence[ExternalMarkdownSection],
        enemy_race: str | None,
        *,
        player_race: str | None = None,
    ) -> str:
        include_needles = [needle.strip().lower() for needle in ref.include_sections if needle.strip()]
        exclude_needles = [needle.strip().lower() for needle in ref.exclude_sections if needle.strip()]

        selected: list[ExternalMarkdownSection] = []
        for section in sections:
            title_lower = section.title.lower()
            parent_lower = section.parent_title.lower() if section.parent_title else ""

            if include_needles:
                title_hit = any(needle in title_lower for needle in include_needles)
                parent_hit = (
                    section.level == 3
                    and bool(parent_lower)
                    and any(needle in parent_lower for needle in include_needles)
                )
                if not (title_hit or parent_hit):
                    continue

            if exclude_needles:
                if any(needle in title_lower for needle in exclude_needles):
                    continue
                if parent_lower and any(needle in parent_lower for needle in exclude_needles):
                    continue

            if ref.matchup_aware and enemy_race is not None:
                parent_races = (
                    _detect_matchup_races(section.parent_title, player_race=player_race)
                    if section.parent_title
                    else set()
                )
                if parent_races and enemy_race not in parent_races:
                    continue
                title_races = _detect_matchup_races(section.title, player_race=player_race)
                if title_races and enemy_race not in title_races:
                    continue

            selected.append(section)

        blocks: list[str] = []
        for idx, section in enumerate(selected):
            body = section.body.strip()
            if section.level == 2:
                if body:
                    blocks.append(f"## {section.title}\n\n{body}")
                else:
                    has_child = False
                    for nxt in selected[idx + 1 :]:
                        if nxt.level == 2:
                            break
                        if nxt.parent_title == section.title and nxt.body.strip():
                            has_child = True
                            break
                    if has_child:
                        blocks.append(f"## {section.title}")
            else:
                if body:
                    blocks.append(f"### {section.title}\n\n{body}")

        rendered = "\n\n".join(blocks).strip()
        if not rendered:
            return ""
        return _truncate_text(rendered, ref.max_chars)

    def render_for_match(
        self,
        enemy_race: str | None = None,
        *,
        player_race: str | None = None,
    ) -> str:
        """Render all configured external references for the current match (with mtime hot-reload).

        When ``player_race`` is provided, generic mirror headings (``内战`` / ``mirror`` without
        an explicit race) resolve strictly to ``player_race``. When omitted, bare generic mirror
        headings are kept conservatively so standalone callers do not falsely drop mirror notes.
        """
        if not self.references:
            return ""

        normalized_enemy_race = _normalize_race(enemy_race)
        normalized_player_race = _normalize_race(player_race)
        rendered_parts: list[str] = []
        for idx, ref in enumerate(self.references):
            sections = self._load_sections(idx)
            if not sections:
                continue
            rendered = self._filter_and_render(
                ref,
                sections,
                normalized_enemy_race,
                player_race=normalized_player_race,
            )
            if rendered:
                rendered_parts.append(rendered)

        if not rendered_parts:
            return ""
        return f"{_EXTERNAL_REFERENCES_HEADER}\n\n" + "\n\n".join(rendered_parts)
