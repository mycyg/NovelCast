from __future__ import annotations

import platform
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .audio import ffmpeg_executable
from .config import Settings
from .director import DirectorAgent
from .jobs import JobManager
from .model_manager import ModelManager
from .providers.registry import ProviderRegistry
from .schemas import (
    ApproveRequest,
    ChapterPlan,
    CharacterPatch,
    DirectorChatRequest,
    GenerateChapterRequest,
    HealthReport,
    ImportRequest,
    Job,
    JobKind,
    ProjectConfig,
    VoiceAuditionRequest,
    VoiceProfile,
)
from .service import ProjectService


class SecretRequest(BaseModel):
    secret_ref: str = Field(min_length=3, max_length=200)
    value: str = Field(min_length=1, max_length=20_000)


class TextImportRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1)
    config: ProjectConfig | None = None


class MirrorPreviewRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1000)


class MirrorApplyRequest(MirrorPreviewRequest):
    expected_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    confirmed: bool = False


class EvidenceSearchRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=8)
    before_chapter: int | None = Field(default=None, ge=1)
    limit_per_query: int = Field(default=6, ge=1, le=20)


class AppContext:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.projects = ProjectService(settings)
        self.providers = ProviderRegistry(allow_fake=settings.fake_providers)
        self.jobs = JobManager(
            self.projects, self.providers, poll_seconds=settings.worker_poll_seconds
        )
        self.models = ModelManager(settings)
        self.director = DirectorAgent(self.projects, self.jobs)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.prepare()
    context = AppContext(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await context.jobs.start()
        yield
        await context.jobs.stop()

    app = FastAPI(
        title="NovelCast Local API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.context = context
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["tauri://localhost", "http://localhost:1420", "http://127.0.0.1:1420"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    async def require_token(
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        expected = f"Bearer {settings.auth_token}"
        if authorization is None or not _constant_time_equal(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid local session token"
            )

    protected = Depends(require_token)

    @app.exception_handler(KeyError)
    async def not_found(_: Request, error: KeyError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=404, content={"detail": f"Not found: {error.args[0]}"})

    @app.exception_handler(ValueError)
    async def invalid_state(_: Request, error: ValueError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.get("/v1/health", response_model=HealthReport)
    async def health() -> HealthReport:
        return HealthReport(
            status="ok",
            version=__version__,
            database=settings.registry_path.exists(),
            ffmpeg=bool(ffmpeg_executable()),
            calibre=bool(shutil.which("ebook-convert")),
            tesseract=bool(shutil.which("tesseract")),
            platform=f"{platform.system()} {platform.machine()}",
        )

    @app.get("/v1/providers", dependencies=[protected])
    async def providers() -> list[dict[str, Any]]:
        return await context.providers.report()

    @app.get("/v1/models", dependencies=[protected])
    async def models():
        return context.models.catalog()

    @app.post("/v1/models/{model_id}/accept-license", dependencies=[protected], status_code=204)
    async def accept_model_license(model_id: str) -> None:
        context.models.accept_license(model_id)

    @app.post("/v1/models/{model_id}/install", dependencies=[protected])
    async def install_model(model_id: str):
        return context.models.install(
            model_id, token=context.providers.get_secret("provider.huggingface.token")
        )

    @app.delete("/v1/models/{model_id}", dependencies=[protected], status_code=204)
    async def remove_model(model_id: str, confirmed: bool = False) -> None:
        context.models.remove(model_id, confirmed=confirmed)

    @app.put("/v1/secrets", dependencies=[protected], status_code=204)
    async def put_secret(body: SecretRequest) -> None:
        context.providers.set_secret(body.secret_ref, body.value)

    @app.get("/v1/projects", dependencies=[protected])
    async def list_projects():
        return context.projects.list_projects()

    @app.post("/v1/projects/import", dependencies=[protected])
    async def import_project(body: ImportRequest):
        return context.projects.import_path(Path(body.path), body.config)

    @app.post("/v1/projects/import-text", dependencies=[protected])
    async def import_text(body: TextImportRequest):
        return context.projects.import_text(body.title, body.text, body.config)

    @app.get("/v1/projects/{project_id}", dependencies=[protected])
    async def get_project(project_id: str):
        summary, _, _ = context.projects.project(project_id)
        return summary

    @app.put("/v1/projects/{project_id}/config", dependencies=[protected])
    async def update_project_config(project_id: str, body: ProjectConfig):
        return context.projects.update_config(project_id, body)

    @app.get("/v1/projects/{project_id}/chapters", dependencies=[protected])
    async def list_chapters(project_id: str):
        _, _, database = context.projects.project(project_id)
        return database.list_chapters()

    @app.get("/v1/projects/{project_id}/chapters/{chapter_id}", dependencies=[protected])
    async def get_chapter(project_id: str, chapter_id: str):
        _, _, database = context.projects.project(project_id)
        return {
            "chapter": database.get_chapter(chapter_id),
            "outputs": database.get_chapter_outputs(chapter_id),
        }

    @app.put("/v1/projects/{project_id}/chapters/{chapter_id}/script", dependencies=[protected])
    async def update_script(project_id: str, chapter_id: str, body: ChapterPlan):
        return context.projects.update_script(project_id, chapter_id, body)

    @app.get("/v1/projects/{project_id}/characters", dependencies=[protected])
    async def list_characters(project_id: str):
        _, _, database = context.projects.project(project_id)
        return database.list_characters()

    @app.patch("/v1/projects/{project_id}/characters/{character_id}", dependencies=[protected])
    async def patch_character(project_id: str, character_id: str, body: CharacterPatch):
        return context.projects.update_character(project_id, character_id, body)

    @app.post(
        "/v1/projects/{project_id}/characters/{character_id}/auditions", dependencies=[protected]
    )
    async def audition_voice(project_id: str, character_id: str, body: VoiceAuditionRequest):
        return context.jobs.enqueue(
            project_id,
            JobKind.CAST_VOICE,
            payload={"character_id": character_id, **body.model_dump(mode="json")},
            force=True,
        )

    @app.post("/v1/projects/{project_id}/characters/{character_id}/voice", dependencies=[protected])
    async def approve_voice(
        project_id: str,
        character_id: str,
        body: VoiceProfile,
        identity_id: str | None = None,
    ):
        profile = body.model_copy(update={"approved": True})
        if identity_id:
            _, _, database = context.projects.project(project_id)
            card = database.get_character(character_id)
            if not any(identity.id == identity_id for identity in card.identities):
                raise HTTPException(status_code=404, detail="身份档案不存在")
            identities = [
                identity.model_copy(update={"voice_profile": profile})
                if identity.id == identity_id
                else identity
                for identity in card.identities
            ]
            default_profile = (
                profile if identities and identities[0].id == identity_id else card.voice_profile
            )
            return context.projects.update_character(
                project_id,
                character_id,
                CharacterPatch(
                    identities=identities,
                    voice_profile=default_profile,
                ),
            )
        return context.projects.update_character(
            project_id, character_id, CharacterPatch(voice_profile=profile)
        )

    @app.get("/v1/projects/{project_id}/memory", dependencies=[protected])
    async def project_memory(project_id: str):
        _, _, database = context.projects.project(project_id)
        return {
            "story_bible": database.get_metadata("story_bible", {}),
            "chapter_map": database.get_metadata("chapter_map", []),
            "revisions": database.memory_revisions(),
        }

    @app.post("/v1/projects/{project_id}/mirror/preview", dependencies=[protected])
    async def preview_mirror(project_id: str, body: MirrorPreviewRequest):
        return context.projects.preview_mirror(project_id, body.path)

    @app.post("/v1/projects/{project_id}/mirror/apply", dependencies=[protected])
    async def apply_mirror(project_id: str, body: MirrorApplyRequest):
        return context.projects.apply_mirror(
            project_id,
            body.path,
            body.expected_sha256,
            confirmed=body.confirmed,
        )

    @app.get("/v1/projects/{project_id}/search", dependencies=[protected])
    async def search_sources(
        project_id: str, q: Annotated[str, Query(min_length=1)], limit: int = 8
    ):
        _, _, database = context.projects.project(project_id)
        return database.search_sources(q, min(max(limit, 1), 50))

    @app.post("/v1/projects/{project_id}/evidence/search", dependencies=[protected])
    async def search_evidence(project_id: str, body: EvidenceSearchRequest):
        _, _, database = context.projects.project(project_id)
        return database.grep_sources(
            body.queries,
            before_ordinal=body.before_chapter,
            limit_per_query=body.limit_per_query,
        )

    @app.post("/v1/projects/{project_id}/analyze", dependencies=[protected], response_model=Job)
    async def analyze(project_id: str, force: bool = False):
        return context.jobs.enqueue(project_id, JobKind.ANALYZE_BOOK, force=force)

    @app.post("/v1/projects/{project_id}/generate", dependencies=[protected], response_model=Job)
    async def generate(project_id: str, body: GenerateChapterRequest):
        _, _, database = context.projects.project(project_id)
        if not database.get_chapter(body.chapter_id).summary:
            raise HTTPException(status_code=409, detail="请先完成全书分析")
        return context.jobs.enqueue(
            project_id,
            JobKind.GENERATE_CHAPTER,
            chapter_id=body.chapter_id,
            payload={"scope": body.scope},
            force=body.force,
        )

    @app.post("/v1/projects/{project_id}/export", dependencies=[protected], response_model=Job)
    async def export_project(project_id: str):
        return context.jobs.enqueue(project_id, JobKind.EXPORT_PROJECT)

    @app.get("/v1/projects/{project_id}/jobs", dependencies=[protected])
    async def list_jobs(project_id: str, limit: int = 100):
        _, _, database = context.projects.project(project_id)
        return database.list_jobs(min(max(limit, 1), 500))

    @app.get("/v1/projects/{project_id}/jobs/{job_id}", dependencies=[protected])
    async def get_job(project_id: str, job_id: str):
        _, _, database = context.projects.project(project_id)
        return database.get_job(job_id)

    @app.post("/v1/projects/{project_id}/jobs/{job_id}/cancel", dependencies=[protected])
    async def cancel_job(project_id: str, job_id: str):
        return context.jobs.cancel(project_id, job_id)

    @app.post("/v1/projects/{project_id}/jobs/{job_id}/approve", dependencies=[protected])
    async def approve_job(project_id: str, job_id: str, body: ApproveRequest):
        return context.jobs.approve(project_id, job_id, body.revision_note)

    @app.post("/v1/projects/{project_id}/director", dependencies=[protected])
    async def director(project_id: str, body: DirectorChatRequest):
        return context.director.respond(project_id, body.message)

    @app.get("/v1/projects/{project_id}/files", dependencies=[protected])
    async def project_file(project_id: str, path: str):
        _, project_dir, _ = context.projects.project(project_id)
        target = (project_dir / path).resolve()
        if project_dir.resolve() not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(target)

    return app


def _constant_time_equal(left: str, right: str) -> bool:
    import hmac

    return hmac.compare_digest(left.encode(), right.encode())
