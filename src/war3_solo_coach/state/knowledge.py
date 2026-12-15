from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

_TAGGED_HEADING_RE = re.compile(r"^##\s+\[(prompt|review|meta)\]\s+(.+?)\s*$", re.IGNORECASE)
_UNTAGGED_H2_RE = re.compile(r"^##\s+(?!#)")
_HORIZONTAL_RULE_RE = re.compile(r"^\s*-{3,}\s*$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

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

    def render_prompt(self, mode: Literal["live", "replay"] = "live") -> str:
        if mode not in ("live", "replay"):
            raise ValueError(f"Unsupported prompt mode: {mode}")
        blocks = [
            f"## {section.title}\n\n{section.body}"
            for section in self.prompt_sections()
            if section.body.strip()
        ]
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
