from __future__ import annotations

import re

from .jobs import JobManager
from .schemas import DirectorChatResponse, DirectorToolCall, JobKind
from .service import ProjectService


class DirectorAgent:
    """A deliberately narrow agent: every mutation maps to an explicit app tool."""

    ALLOWED_TOOLS = {
        "analyze_book",
        "list_characters",
        "list_jobs",
        "search_evidence",
        "generate_chapter",
        "rerun_chapter",
        "export_project",
    }

    def __init__(self, projects: ProjectService, jobs: JobManager):
        self.projects = projects
        self.jobs = jobs

    def respond(self, project_id: str, message: str) -> DirectorChatResponse:
        text = message.strip()
        calls: list[DirectorToolCall] = []
        _, _, database = self.projects.project(project_id)
        if re.search(r"分析(全书|小说|故事)|全书分析", text):
            job = self.jobs.enqueue(project_id, JobKind.ANALYZE_BOOK)
            calls.append(
                DirectorToolCall(
                    name="analyze_book",
                    arguments={},
                    result={"job_id": job.id, "status": job.status.value},
                )
            )
            return DirectorChatResponse(message="全书分析已进入作业队列。", tool_calls=calls)

        chapter_match = re.search(r"(?:生成|重跑|制作).*?第?\s*(\d+)\s*章?", text)
        if chapter_match:
            ordinal = int(chapter_match.group(1))
            chapter = next(
                (item for item in database.list_chapters() if item.ordinal == ordinal), None
            )
            if chapter is None:
                return DirectorChatResponse(message=f"没有找到第 {ordinal} 章。")
            force = bool(re.search(r"重跑|重新|强制", text))
            job = self.jobs.enqueue(
                project_id,
                JobKind.GENERATE_CHAPTER,
                chapter_id=chapter.id,
                payload={"scope": "full"},
                force=force,
            )
            calls.append(
                DirectorToolCall(
                    name="rerun_chapter" if force else "generate_chapter",
                    arguments={"chapter_id": chapter.id},
                    result={"job_id": job.id, "status": job.status.value},
                )
            )
            return DirectorChatResponse(
                message=f"《{chapter.title}》已进入生成队列。", tool_calls=calls
            )

        search_match = re.search(r"(?:检索|搜索|查找)(?:原文|证据|小说)?[：:\s]*(.+)", text)
        if search_match:
            query = search_match.group(1).strip(" 。！？?：:「」『』\"'")
            before_match = re.search(r"第?\s*(\d+)\s*章(?:之前|以前)", query)
            before_ordinal = int(before_match.group(1)) if before_match else None
            if before_match:
                query = (query[: before_match.start()] + query[before_match.end() :]).strip()
            if not query:
                return DirectorChatResponse(message="请给出要检索的人名、别名、物件或地点。")
            hits = database.grep_sources([query], before_ordinal=before_ordinal, limit_per_query=8)
            calls.append(
                DirectorToolCall(
                    name="search_evidence",
                    arguments={"queries": [query], "before_chapter": before_ordinal},
                    result={"hits": hits},
                )
            )
            return DirectorChatResponse(
                message=f"找到 {len(hits)} 条带原文引用的证据。", tool_calls=calls
            )

        if re.search(r"角色|人物", text):
            characters = database.list_characters()
            calls.append(
                DirectorToolCall(
                    name="list_characters",
                    arguments={},
                    result={
                        "characters": [
                            {"id": item.id, "name": item.name, "role": item.role}
                            for item in characters
                        ]
                    },
                )
            )
            names = "、".join(item.name for item in characters) or "尚未识别角色"
            return DirectorChatResponse(message=f"当前角色：{names}。", tool_calls=calls)

        if re.search(r"任务|作业|进度|队列", text):
            jobs = database.list_jobs(20)
            calls.append(
                DirectorToolCall(
                    name="list_jobs",
                    arguments={},
                    result={
                        "jobs": [
                            {
                                "id": item.id,
                                "kind": item.kind.value,
                                "status": item.status.value,
                                "progress": item.progress,
                            }
                            for item in jobs
                        ]
                    },
                )
            )
            active = [
                item
                for item in jobs
                if item.status.value in {"pending", "running", "waiting_review"}
            ]
            return DirectorChatResponse(
                message=f"共有 {len(active)} 个进行中或待审作业。", tool_calls=calls
            )

        if re.search(r"导出|工程包", text):
            job = self.jobs.enqueue(project_id, JobKind.EXPORT_PROJECT)
            calls.append(
                DirectorToolCall(
                    name="export_project",
                    arguments={},
                    result={"job_id": job.id, "status": job.status.value},
                )
            )
            return DirectorChatResponse(message="工程包导出已进入队列。", tool_calls=calls)

        return DirectorChatResponse(
            message=("我可以分析全书、列出角色、生成或重跑指定章节、查看作业进度和导出工程包。")
        )
