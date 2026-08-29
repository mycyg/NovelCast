from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .db import ProjectDatabase
from .schemas import ChapterPlan, CharacterCard, DialogueLine, Scene


class MirrorChange(BaseModel):
    path: str
    before: Any = None
    after: Any = None


class MirrorPreview(BaseModel):
    path: str
    schema_id: str
    valid: bool
    sha256: str
    changes: list[MirrorChange] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    parsed: dict[str, Any] | None = None


FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
SCENE_COMMENT = re.compile(r"<!--\s*novelcast-scene\s+(\{.*?\})\s*-->")
LINE_BLOCK = re.compile(
    r"\*\*(?P<speaker>.+?)\*\*（(?P<performance>.*?)）:\s*(?P<text>.*?)\s*`\[.*?\]`\s*\n"
    r"<!--\s*novelcast-line\s+(?P<meta>\{.*?\})\s*-->",
    re.S,
)


def resolve_mirror_path(project_dir: Path, relative_path: str) -> Path:
    root = (project_dir / "mirror").resolve()
    target = (root / relative_path).resolve()
    if root not in target.parents or target.suffix.lower() not in {".md", ".json"}:
        raise ValueError("Mirror path must be a Markdown or JSON file inside the mirror directory")
    if not target.is_file():
        raise FileNotFoundError(relative_path)
    return target


def preview_file(project_dir: Path, database: ProjectDatabase, relative_path: str) -> MirrorPreview:
    target = resolve_mirror_path(project_dir, relative_path)
    content = target.read_text("utf-8")
    sha256 = hashlib.sha256(content.encode()).hexdigest()
    try:
        schema_id, parsed, current = _parse_and_current(content, target, database)
        return MirrorPreview(
            path=relative_path,
            schema_id=schema_id,
            valid=True,
            sha256=sha256,
            changes=_diff(current, parsed),
            parsed=parsed,
        )
    except Exception as error:
        return MirrorPreview(
            path=relative_path,
            schema_id="unknown",
            valid=False,
            sha256=sha256,
            errors=[f"{type(error).__name__}: {error}"],
        )


def _parse_and_current(
    content: str, target: Path, database: ProjectDatabase
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    match = FRONTMATTER.match(content)
    if not match:
        raise ValueError("Missing YAML frontmatter")
    metadata = yaml.safe_load(match.group(1)) or {}
    schema_id = str(metadata.get("schema", ""))
    body = content[match.end() :]
    if schema_id == "novelcast/character@1":
        parsed = _parse_character(metadata, body)
        current = database.get_character(parsed.id).model_dump(mode="json")
        return schema_id, parsed.model_dump(mode="json"), current
    if schema_id == "novelcast/chapter-script@1":
        parsed = _parse_script(metadata, body, database)
        current_outputs = database.get_chapter_outputs(parsed.chapter_id)
        current = ChapterPlan.model_validate(current_outputs["plan"]).model_dump(mode="json")
        return schema_id, parsed.model_dump(mode="json"), current
    if schema_id == "novelcast/story-bible@1":
        parsed = _parse_story_bible(body)
        return schema_id, parsed, database.get_metadata("story_bible", {})
    raise ValueError(f"This mirror schema is read-only or unsupported: {schema_id or target.name}")


def _parse_character(metadata: dict[str, Any], body: str) -> CharacterCard:
    heading = re.search(r"^#\s+.+?\n\n", body, re.M)
    state_heading = body.find("\n## 当前状态")
    description = (
        body[heading.end() : state_heading].strip() if heading and state_heading >= 0 else ""
    )
    state_match = re.search(r"## 当前状态\s*\n\n```json\s*\n(.*?)\n```", body, re.S)
    current_state = json.loads(state_match.group(1)) if state_match else {}
    data = {key: value for key, value in metadata.items() if key != "schema"}
    data["description"] = description
    data["current_state"] = current_state
    return CharacterCard.model_validate(data)


def _parse_script(metadata: dict[str, Any], body: str, database: ProjectDatabase) -> ChapterPlan:
    chapter_id = str(metadata["chapter_id"])
    current = ChapterPlan.model_validate(database.get_chapter_outputs(chapter_id)["plan"])
    title_match = re.search(r"^#\s+(.+?)\n", body, re.M)
    first_scene = re.search(r"^##\s+", body, re.M)
    synopsis_start = title_match.end() if title_match else 0
    synopsis_end = first_scene.start() if first_scene else len(body)
    synopsis = body[synopsis_start:synopsis_end].strip()
    scene_parts = list(re.finditer(r"^##\s+(.+?)\n", body, re.M))
    scenes: list[Scene] = []
    for index, scene_heading in enumerate(scene_parts):
        end = scene_parts[index + 1].start() if index + 1 < len(scene_parts) else len(body)
        block = body[scene_heading.end() : end]
        scene_match = SCENE_COMMENT.search(block)
        if not scene_match:
            raise ValueError(f"Scene metadata missing after heading: {scene_heading.group(1)}")
        scene_meta = json.loads(scene_match.group(1))
        lines: list[DialogueLine] = []
        for line_match in LINE_BLOCK.finditer(block):
            line_meta = json.loads(line_match.group("meta"))
            lines.append(
                DialogueLine(
                    **line_meta,
                    speaker_name=line_match.group("speaker").strip(),
                    performance=line_match.group("performance").strip() or "neutral",
                    text=line_match.group("text").strip(),
                )
            )
        if not lines:
            raise ValueError(f"Scene contains no parseable lines: {scene_heading.group(1)}")
        scenes.append(
            Scene(
                **scene_meta,
                title=scene_heading.group(1).strip(),
                lines=lines,
            )
        )
    return current.model_copy(
        update={
            "title": title_match.group(1).strip() if title_match else current.title,
            "synopsis": synopsis,
            "scenes": scenes,
        }
    )


def _parse_story_bible(body: str) -> dict[str, Any]:
    sections: dict[str, str] = {}
    headings = list(re.finditer(r"^##\s+(.+?)\n", body, re.M))
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        sections[heading.group(1).strip()] = body[heading.end() : end].strip()

    def bullets(name: str) -> list[str]:
        return [
            match.group(1).strip()
            for match in re.finditer(r"^-\s+(.+)$", sections.get(name, ""), re.M)
        ]

    return {
        "premise": sections.get("故事概览", "").strip(),
        "world_rules": bullets("世界规则"),
        "story_arcs": bullets("全局故事弧"),
        "foreshadowing": bullets("伏笔"),
    }


def _diff(before: Any, after: Any, path: str = "$") -> list[MirrorChange]:
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        changes: list[MirrorChange] = []
        for key in sorted(before.keys() | after.keys()):
            changes.extend(_diff(before.get(key), after.get(key), f"{path}.{key}"))
        return changes
    if isinstance(before, list) and isinstance(after, list):
        return [MirrorChange(path=path, before=before, after=after)]
    return [MirrorChange(path=path, before=before, after=after)]
