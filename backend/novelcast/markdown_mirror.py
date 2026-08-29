from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .db import ProjectDatabase
from .retrieval import RetrievalReceipt
from .schemas import (
    ChapterPlan,
    CharacterCard,
    ContinuityReport,
    CueSheet,
    MemoryDelta,
    ProjectConfig,
)


def _frontmatter(data: dict[str, Any]) -> str:
    return "---\n" + yaml.safe_dump(data, allow_unicode=True, sort_keys=False) + "---\n\n"


class MarkdownMirror:
    def __init__(self, project_dir: Path, database: ProjectDatabase):
        self.project_dir = project_dir
        self.database = database
        self.root = project_dir / "mirror"

    def export_all(self, config: ProjectConfig) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._write_story_bible(config)
        self._write_timeline()
        self._write_threads()
        for character in self.database.list_characters():
            self.write_character(character)
        for chapter in self.database.list_chapters():
            outputs = self.database.get_chapter_outputs(chapter.id)
            self.write_chapter(chapter.id, outputs)

    def _write_story_bible(self, config: ProjectConfig) -> None:
        data = self.database.get_metadata("story_bible", {})
        content = _frontmatter(
            {
                "schema": "novelcast/story-bible@1",
                "title": config.title,
                "language": config.language,
                "revision": self.database.get_metadata("analysis_revision", 0),
            }
        )
        content += f"# {config.title}\n\n"
        content += f"## 故事概览\n\n{data.get('premise', '待全书分析')}\n\n"
        content += "## 世界规则\n\n"
        for rule in data.get("world_rules", []):
            content += f"- {rule}\n"
        content += "\n## 全局故事弧\n\n"
        for arc in data.get("story_arcs", []):
            content += f"- {arc}\n"
        content += "\n## 伏笔\n\n"
        for setup in data.get("foreshadowing", []):
            content += f"- {setup}\n"
        (self.root / "故事圣经.md").write_text(content, "utf-8")

    def _write_timeline(self) -> None:
        revisions = self.database.memory_revisions()
        content = _frontmatter({"schema": "novelcast/timeline@1", "revisions": len(revisions)})
        content += "# 时间线\n\n"
        for revision in revisions:
            if revision.get("status") != "active":
                continue
            for event in revision["delta"].get("timeline_events", []):
                content += f"- **第 {event.get('chapter', '?')} 章** {event.get('event', '')}\n"
        (self.root / "时间线.md").write_text(content, "utf-8")

    def _write_threads(self) -> None:
        revisions = self.database.memory_revisions()
        content = _frontmatter({"schema": "novelcast/story-threads@1"}) + "# 情节线程\n\n"
        opened: list[dict[str, Any]] = []
        closed: set[str] = set()
        for revision in revisions:
            if revision.get("status") != "active":
                continue
            opened.extend(revision["delta"].get("threads_opened", []))
            closed.update(revision["delta"].get("threads_closed", []))
        for item in opened:
            marker = "x" if item.get("id") in closed else " "
            content += f"- [{marker}] {item.get('title', item.get('id', '未命名线程'))}\n"
        (self.root / "情节线程.md").write_text(content, "utf-8")

    def write_character(self, character: CharacterCard) -> None:
        directory = self.root / "角色"
        directory.mkdir(parents=True, exist_ok=True)
        meta = character.model_dump(mode="json", exclude={"description", "current_state"})
        content = _frontmatter({"schema": "novelcast/character@1", **meta})
        content += f"# {character.name}\n\n{character.description}\n\n"
        content += "## 当前状态\n\n```json\n"
        content += json.dumps(character.current_state, ensure_ascii=False, indent=2)
        content += "\n```\n"
        (directory / f"{_safe_name(character.name)}.md").write_text(content, "utf-8")

    def write_chapter(self, chapter_id: str, outputs: dict[str, Any]) -> None:
        chapter = self.database.get_chapter(chapter_id)
        directory = self.root / "章节" / f"{chapter.ordinal:04d}-{_safe_name(chapter.title)}"
        directory.mkdir(parents=True, exist_ok=True)
        if outputs.get("plan"):
            plan = ChapterPlan.model_validate(outputs["plan"])
            script = _frontmatter(
                {
                    "schema": "novelcast/chapter-script@1",
                    "chapter_id": chapter.id,
                    "content_revision": chapter.content_revision,
                    "status": chapter.status,
                }
            )
            script += f"# {plan.title}\n\n{plan.synopsis}\n\n"
            for scene in plan.scenes:
                script += f"## {scene.title}\n\n"
                script += (
                    "<!-- novelcast-scene "
                    + json.dumps(
                        {
                            "id": scene.id,
                            "location": scene.location,
                            "time_hint": scene.time_hint,
                            "dramatic_goal": scene.dramatic_goal,
                            "source_refs": scene.source_refs,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + " -->\n\n"
                )
                for line in scene.lines:
                    refs = ", ".join(line.source_refs) if line.source_refs else "bridge"
                    script += (
                        f"**{line.speaker_name}**（{line.performance}）: {line.text} `[{refs}]`\n"
                    )
                    script += (
                        "<!-- novelcast-line "
                        + json.dumps(
                            {
                                "id": line.id,
                                "kind": line.kind,
                                "speaker_id": line.speaker_id,
                                "identity_id": line.identity_id,
                                "identity_name": line.identity_name,
                                "source_refs": line.source_refs,
                                "bridge": line.bridge,
                                "pause_after_ms": line.pause_after_ms,
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + " -->\n\n"
                    )
            (directory / "脚本.md").write_text(script, "utf-8")
            (directory / "场景计划.json").write_text(plan.model_dump_json(indent=2), "utf-8")
        if outputs.get("cue_sheet"):
            cues = CueSheet.model_validate(outputs["cue_sheet"])
            (directory / "cue-sheet.json").write_text(cues.model_dump_json(indent=2), "utf-8")
        if outputs.get("continuity"):
            report = ContinuityReport.model_validate(outputs["continuity"])
            content = (
                _frontmatter(
                    {
                        "schema": "novelcast/continuity@1",
                        "passed": report.passed,
                        "checked_at": report.checked_at.isoformat(),
                    }
                )
                + "# 连续性报告\n\n"
            )
            content += "未发现阻断问题。\n" if not report.issues else ""
            for issue in report.issues:
                content += f"- **{issue.severity} / {issue.code}** {issue.message}\n"
            (directory / "连续性报告.md").write_text(content, "utf-8")
        if outputs.get("memory_delta"):
            delta = MemoryDelta.model_validate(outputs["memory_delta"])
            content = _frontmatter({"schema": "novelcast/memory-delta@1", "chapter_id": chapter.id})
            content += "# 记忆增量\n\n```json\n"
            content += delta.model_dump_json(indent=2)
            content += "\n```\n"
            (directory / "记忆增量.md").write_text(content, "utf-8")
        if outputs.get("retrieval"):
            receipt = RetrievalReceipt.model_validate(outputs["retrieval"])
            content = _frontmatter(
                {
                    "schema": "novelcast/retrieval-receipt@1",
                    "chapter_id": chapter.id,
                    "strategy": receipt.strategy,
                    "rounds": receipt.rounds,
                    "candidate_count": receipt.candidate_count,
                }
            )
            content += f"# 《{chapter.title}》检索收据\n\n"
            content += f"检索目标：{receipt.plan.goal}\n\n"
            content += "## 检索词\n\n"
            for probe in receipt.plan.probes:
                content += f"- `{probe.query}` — {probe.reason}\n"
            content += "\n## 入选证据\n\n"
            if not receipt.selected:
                content += "此前章节未找到可用证据。\n"
            for hit in receipt.selected:
                channels = ", ".join(hit.channels)
                content += (
                    f"- **第 {hit.chapter_ordinal} 章《{hit.chapter_title}》** "
                    f"`{hit.source_ref}` · {channels} — {hit.reason}\n\n"
                    f"  > {hit.excerpt}\n"
                )
            content += f"\n停止条件：{receipt.stop_reason}\n"
            (directory / "检索收据.md").write_text(content, "utf-8")
            (directory / "检索收据.json").write_text(receipt.model_dump_json(indent=2), "utf-8")


def _safe_name(value: str) -> str:
    return (
        "".join("_" if character in '/\\:*?"<>|' else character for character in value).strip()
        or "未命名"
    )
