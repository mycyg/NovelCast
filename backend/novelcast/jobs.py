from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from .db import ProjectDatabase
from .pipeline import PipelineCancelled, ProductionPipeline, content_hash
from .providers.registry import ProviderRegistry
from .schemas import GenerationProgressEvent, Job, JobKind, JobStatus
from .service import ProjectService


class JobManager:
    def __init__(
        self, projects: ProjectService, providers: ProviderRegistry, poll_seconds: float = 0.15
    ):
        self.projects = projects
        self.providers = providers
        self.pipeline = ProductionPipeline(providers)
        self.poll_seconds = poll_seconds
        self._worker: asyncio.Task[None] | None = None
        self._stopping = False

    async def start(self) -> None:
        self._stopping = False
        for project in self.projects.list_projects():
            _, _, database = self.projects.project(project.id)
            database.recover_interrupted_jobs()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="novelcast-job-worker")

    async def stop(self) -> None:
        self._stopping = True
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def enqueue(
        self,
        project_id: str,
        kind: JobKind,
        *,
        chapter_id: str | None = None,
        scene_id: str | None = None,
        payload: dict[str, Any] | None = None,
        force: bool = False,
    ) -> Job:
        summary, _, database = self.projects.project(project_id)
        payload = payload or {}
        input_hash = content_hash(
            {
                "kind": kind.value,
                "chapter_id": chapter_id,
                "scene_id": scene_id,
                "payload": payload,
                "config": summary.config.model_dump(mode="json"),
                "chapter_revision": (
                    database.get_chapter(chapter_id).model_dump(mode="json") if chapter_id else None
                ),
            }
        )
        if not force:
            cached = database.find_cached_job(kind, input_hash)
            if cached is not None:
                return cached
        job = Job(
            id=str(uuid4()),
            project_id=project_id,
            kind=kind,
            status=JobStatus.PENDING,
            chapter_id=chapter_id,
            scene_id=scene_id,
            input_hash=input_hash,
            payload=payload,
        )
        database.create_job(job)
        if force:
            database.supersede_review_jobs(kind, chapter_id, excluding_job_id=job.id)
        self.projects.registry.touch(project_id)
        return job

    def cancel(self, project_id: str, job_id: str) -> Job:
        _, _, database = self.projects.project(project_id)
        job = database.get_job(job_id)
        if job.status not in {JobStatus.PENDING, JobStatus.RUNNING}:
            return job
        return database.update_job(job_id, status=JobStatus.CANCELLED, stage="cancelled")

    def approve(self, project_id: str, job_id: str, note: str) -> Job:
        _, project_dir, database = self.projects.project(project_id)
        job = database.get_job(job_id)
        if job.status != JobStatus.WAITING_REVIEW:
            raise ValueError("Only a job waiting for review can be approved")
        if job.chapter_id:
            outputs = database.get_chapter_outputs(job.chapter_id)
            continuity = outputs.get("continuity") or {}
            if not continuity.get("passed", False):
                raise ValueError(
                    "Continuity errors must be resolved before memory can be committed"
                )
            result = dict(job.result or {})
            if result.get("memory_commit_required", True):
                revision = database.commit_memory(
                    job.chapter_id, outputs.get("memory_delta") or {}, note
                )
                result["memory_revision"] = revision
            from .markdown_mirror import MarkdownMirror

            summary, _, _ = self.projects.project(project_id)
            MarkdownMirror(project_dir, database).export_all(summary.config)
        else:
            result = job.result or {}
        return database.update_job(
            job_id,
            status=JobStatus.SUCCEEDED,
            stage="approved",
            progress=1.0,
            result=result,
        )

    async def _run(self) -> None:
        while not self._stopping:
            handled = False
            for project in self.projects.list_projects():
                _, project_dir, database = self.projects.project(project.id)
                job = database.next_pending_job()
                if job is None:
                    continue
                handled = True
                await self._execute(project.config, project_dir, database, job)
                break
            if not handled:
                await asyncio.sleep(self.poll_seconds)

    async def _execute(
        self,
        config: Any,
        project_dir: Path,
        database: ProjectDatabase,
        job: Job,
    ) -> None:
        database.update_job(
            job.id, status=JobStatus.RUNNING, stage="starting", progress=0.01, error=None
        )

        def progress(stage: str, value: float, detail: dict[str, Any] | None = None) -> None:
            current = database.get_job(job.id)
            if current.status != JobStatus.CANCELLED:
                event = GenerationProgressEvent(
                    phase=str((detail or {}).get("phase", "pipeline")),
                    message=stage,
                    current=(detail or {}).get("current"),
                    total=(detail or {}).get("total"),
                    elapsed_seconds=(detail or {}).get("elapsed_seconds"),
                    eta_seconds=(detail or {}).get("eta_seconds"),
                    retry=(detail or {}).get("retry"),
                    metadata=dict((detail or {}).get("metadata", {})),
                )
                database.update_job(job.id, stage=stage, progress=value, detail=event)

        def cancelled() -> bool:
            return database.get_job(job.id).status == JobStatus.CANCELLED

        try:
            if job.kind == JobKind.ANALYZE_BOOK:
                result = await self.pipeline.analyze_book(
                    project_dir=project_dir,
                    database=database,
                    config=config,
                    job_id=job.id,
                    progress=progress,
                    cancelled=cancelled,
                )
            elif job.kind in {JobKind.GENERATE_CHAPTER, JobKind.GENERATE_SCENE}:
                if not job.chapter_id:
                    raise ValueError("Chapter generation requires chapter_id")
                result = await self.pipeline.generate_chapter(
                    project_dir=project_dir,
                    database=database,
                    config=config,
                    chapter_id=job.chapter_id,
                    job_id=job.id,
                    scope=str(job.payload.get("scope", "full")),
                    progress=progress,
                    cancelled=cancelled,
                )
            elif job.kind == JobKind.CAST_VOICE:
                result = await self.pipeline.cast_voice(
                    project_dir=project_dir,
                    database=database,
                    config=config,
                    character_id=str(job.payload["character_id"]),
                    identity_id=(
                        str(job.payload["identity_id"]) if job.payload.get("identity_id") else None
                    ),
                    description=str(job.payload["description"]),
                    reference_text=str(job.payload["reference_text"]),
                    candidates=int(job.payload.get("candidates", 3)),
                    job_id=job.id,
                    progress=progress,
                    cancelled=cancelled,
                )
            elif job.kind == JobKind.EXPORT_PROJECT:
                output = self.projects.export_package(job.project_id)
                result = {"path": str(output), "needs_review": False}
            else:
                raise NotImplementedError(f"Job kind is not implemented: {job.kind}")
            if cancelled():
                return
            needs_review = bool(result.pop("needs_review", False))
            if needs_review:
                database.update_job(
                    job.id,
                    status=JobStatus.WAITING_REVIEW,
                    stage="waiting_review",
                    progress=1.0,
                    result=result,
                )
            else:
                if (
                    result.get("memory_commit_required", True)
                    and job.chapter_id
                    and job.kind
                    in {
                        JobKind.GENERATE_CHAPTER,
                        JobKind.GENERATE_SCENE,
                    }
                ):
                    outputs = database.get_chapter_outputs(job.chapter_id)
                    revision = database.commit_memory(
                        job.chapter_id,
                        outputs.get("memory_delta") or {},
                        "Automatically approved",
                    )
                    result["memory_revision"] = revision
                database.update_job(
                    job.id,
                    status=JobStatus.SUCCEEDED,
                    stage="complete",
                    progress=1.0,
                    detail=None,
                    result=result,
                )
        except PipelineCancelled:
            database.update_job(job.id, status=JobStatus.CANCELLED, stage="cancelled")
        except asyncio.CancelledError:
            database.update_job(job.id, status=JobStatus.PENDING, stage="interrupted")
            raise
        except Exception as error:
            if database.get_job(job.id).status == JobStatus.CANCELLED:
                return
            database.update_job(
                job.id,
                status=JobStatus.FAILED,
                stage="failed",
                error=f"{type(error).__name__}: {error}",
            )
