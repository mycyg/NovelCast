from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import Settings
from .db import ProjectDatabase, Registry
from .ingest import ParsedSource, preserve_source, read_source, split_chapters
from .markdown_mirror import MarkdownMirror
from .mirror_sync import MirrorPreview, preview_file
from .schemas import (
    ChapterPlan,
    CharacterCard,
    CharacterPatch,
    ImportResult,
    ProjectConfig,
    ProjectSummary,
    ProviderConfig,
    ProviderKind,
)


def default_project_config(title: str, base_url: str, model: str) -> ProjectConfig:
    return ProjectConfig(
        title=title,
        providers=[
            ProviderConfig(
                id="deepseek",
                kind=ProviderKind.LLM,
                adapter="openai-compatible",
                model=model,
                base_url=base_url,
                secret_ref="provider.deepseek.api_key",
                options={
                    "max_input_tokens": 1_000_000,
                    "max_output_tokens": 32_000,
                    "thinking": "disabled",
                },
            ),
            ProviderConfig(
                id="qwen3-local-editor",
                kind=ProviderKind.LLM,
                adapter="openai-compatible",
                model="mlx-community/Qwen3-4B-Instruct-2507-4bit",
                base_url="http://127.0.0.1:17829/v1",
                options={
                    "revision": "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
                    "fallback": True,
                    "managed_worker": True,
                },
            ),
            ProviderConfig(
                id="qwen3-embedding",
                kind=ProviderKind.EMBEDDING,
                adapter="openai-compatible-embedding",
                model="mlx-community/Qwen3-Embedding-0.6B-8bit",
                base_url="http://127.0.0.1:17830/v1",
                options={"revision": "407ad2329cd30702720aafe83f74a1ba30fdfbca"},
            ),
            ProviderConfig(
                id="qwen3-tts",
                kind=ProviderKind.TTS,
                adapter="local-audio-http",
                model="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
                base_url="http://127.0.0.1:17831",
                options={
                    "revision": "e7dd0585652209fa0d7783659aad4e8a324de11c",
                    "voice_design_model": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
                    "custom_voice_model": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
                },
            ),
            ProviderConfig(
                id="minimax-music3-mlx",
                kind=ProviderKind.MUSIC,
                adapter="local-audio-http",
                model="mlx-community/MiniMax-Music3-8bit",
                base_url="http://127.0.0.1:17832",
                options={
                    "revision": "10aa4ca578d04c6f5256c1bc22fc8405a09602b5",
                    "supports_cancel_endpoint": True,
                    "supports_request_status": True,
                    "native_negative_prompt": True,
                    "max_duration_seconds": 120,
                    "request_timeout_seconds": 0,
                },
            ),
            ProviderConfig(
                id="clearer-voice-mlx",
                kind=ProviderKind.ENHANCEMENT,
                adapter="local-audio-http",
                model="starkdmi/MossFormer2-SE-fp16",
                base_url="http://127.0.0.1:17835",
                options={
                    "revision": "dd04b1b736b9f49951433b7f051cd8d32eb024b6",
                    "precision": "fp16",
                },
            ),
            ProviderConfig(
                id="stable-audio-music",
                kind=ProviderKind.MUSIC,
                adapter="local-audio-http",
                model="stabilityai/stable-audio-3-sm-music",
                base_url="http://127.0.0.1:17833",
                options={
                    "revision": "d070aac3a1e2c52c88eb7bd3bc6818a47e903fbd",
                    "fallback": True,
                    "supports_cancel_endpoint": True,
                    "native_negative_prompt": True,
                    "max_duration_seconds": 120,
                },
            ),
            ProviderConfig(
                id="stable-audio-sfx",
                kind=ProviderKind.SFX,
                adapter="local-audio-http",
                model="stabilityai/stable-audio-3-sm-sfx",
                base_url="http://127.0.0.1:17833",
                options={
                    "revision": "d070aac3a1e2c52c88eb7bd3bc6818a47e903fbd",
                    "supports_cancel_endpoint": True,
                },
            ),
            ProviderConfig(
                id="whisper-large-v3-turbo",
                kind=ProviderKind.ASR,
                adapter="local-audio-http",
                model="mlx-community/whisper-large-v3-turbo-asr-8bit",
                base_url="http://127.0.0.1:17831",
                enabled=False,
                options={
                    "revision": "f0fca477e0a885ef4a61088d6cbbc8fc25e53268",
                    "fallback": True,
                    "speaker_embedding_base_url": "http://127.0.0.1:17834",
                },
            ),
            ProviderConfig(
                id="qwen3-asr",
                kind=ProviderKind.ASR,
                adapter="local-audio-http",
                model="mlx-community/Qwen3-ASR-1.7B-8bit",
                base_url="http://127.0.0.1:17831",
                options={
                    "revision": "a8379a2e2f9e313c9292cdf1af4055ab56d50d55",
                    "fallback": False,
                    "speaker_embedding_base_url": "http://127.0.0.1:17834",
                },
            ),
        ],
    )


def _upgrade_provider_config(config: ProjectConfig) -> ProjectConfig:
    providers: list[ProviderConfig] = []
    has_enhancement = any(provider.id == "clearer-voice-mlx" for provider in config.providers)
    for provider in config.providers:
        if provider.id == "deepseek":
            provider = provider.model_copy(
                update={
                    "model": "deepseek-v4-flash",
                    "base_url": "https://api.deepseek.com",
                    "options": {
                        **provider.options,
                        "max_input_tokens": 1_000_000,
                        "max_output_tokens": 32_000,
                        "thinking": "disabled",
                    },
                }
            )
        elif provider.id == "minimax-music3-mlx":
            provider = provider.model_copy(
                update={
                    "model": "mlx-community/MiniMax-Music3-8bit",
                    "options": {
                        **provider.options,
                        "revision": "10aa4ca578d04c6f5256c1bc22fc8405a09602b5",
                        "supports_cancel_endpoint": True,
                        "supports_request_status": True,
                        "native_negative_prompt": True,
                        "max_duration_seconds": 120,
                        "request_timeout_seconds": 0,
                    },
                }
            )
        elif provider.id == "stable-audio-music":
            provider = provider.model_copy(
                update={
                    "model": "stabilityai/stable-audio-3-sm-music",
                    "options": {
                        **provider.options,
                        "revision": "d070aac3a1e2c52c88eb7bd3bc6818a47e903fbd",
                        "fallback": True,
                        "supports_cancel_endpoint": True,
                        "native_negative_prompt": True,
                        "max_duration_seconds": 120,
                    },
                }
            )
        elif provider.id == "stable-audio-sfx":
            provider = provider.model_copy(
                update={
                    "model": "stabilityai/stable-audio-3-sm-sfx",
                    "options": {
                        **provider.options,
                        "revision": "d070aac3a1e2c52c88eb7bd3bc6818a47e903fbd",
                        "supports_cancel_endpoint": True,
                    },
                }
            )
        elif provider.id == "whisper-large-v3-turbo":
            provider = provider.model_copy(
                update={
                    "enabled": False,
                    "options": {**provider.options, "fallback": True},
                }
            )
        elif provider.id == "qwen3-asr":
            provider = provider.model_copy(
                update={
                    "options": {
                        **provider.options,
                        "fallback": False,
                        "speaker_embedding_base_url": "http://127.0.0.1:17834",
                    }
                }
            )
        providers.append(provider)
    if not has_enhancement:
        providers.append(
            ProviderConfig(
                id="clearer-voice-mlx",
                kind=ProviderKind.ENHANCEMENT,
                adapter="local-audio-http",
                model="starkdmi/MossFormer2-SE-fp16",
                base_url="http://127.0.0.1:17835",
                options={
                    "revision": "dd04b1b736b9f49951433b7f051cd8d32eb024b6",
                    "precision": "fp16",
                },
            )
        )
    return config.model_copy(update={"providers": providers})


class ProjectService:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.prepare()
        self.registry = Registry(settings.registry_path)

    def import_path(self, path: Path, config: ProjectConfig | None = None) -> ImportResult:
        parsed = read_source(path)
        return self._create_project(parsed, config, source_path=path)

    def import_text(
        self, title: str, text: str, config: ProjectConfig | None = None
    ) -> ImportResult:
        parsed = ParsedSource(title=title, text=text, source_label="clipboard.txt", warnings=[])
        return self._create_project(parsed, config)

    def _create_project(
        self,
        parsed: ParsedSource,
        config: ProjectConfig | None,
        source_path: Path | None = None,
    ) -> ImportResult:
        project_id = str(uuid4())
        project_dir = self.settings.projects_dir / project_id
        project_dir.mkdir(parents=True, exist_ok=False)
        config = config or default_project_config(
            parsed.title, self.settings.deepseek_base_url, self.settings.deepseek_model
        )
        if not config.title.strip():
            config = config.model_copy(update={"title": parsed.title})
        try:
            if source_path is not None:
                preserved = preserve_source(source_path, project_dir)
                source_label = str(preserved.relative_to(project_dir))
            else:
                sources = project_dir / "sources"
                sources.mkdir(parents=True, exist_ok=True)
                preserved = sources / "clipboard.txt"
                preserved.write_text(parsed.text, "utf-8")
                source_label = str(preserved.relative_to(project_dir))
            chapters = split_chapters(
                parsed.text,
                project_id=project_id,
                source_label=source_label,
                fallback_title=parsed.title,
            )
            database = ProjectDatabase(project_dir / "project.sqlite3", project_id)
            database.insert_chapters(chapters)
            database.set_metadata("source", {"label": source_label})
            database.set_metadata("schema_version", 1)
            summary = self.registry.add(project_id, config, project_dir)
            MarkdownMirror(project_dir, database).export_all(config)
            return ImportResult(
                project=summary.model_copy(update={"chapter_count": len(chapters)}),
                chapters=chapters,
                warnings=parsed.warnings,
            )
        except Exception:
            shutil.rmtree(project_dir, ignore_errors=True)
            raise

    def list_projects(self) -> list[ProjectSummary]:
        return self.registry.list()

    def project(self, project_id: str) -> tuple[ProjectSummary, Path, ProjectDatabase]:
        summary, path = self.registry.get(project_id)
        upgraded = _upgrade_provider_config(summary.config)
        if upgraded != summary.config:
            self.registry.update_config(project_id, upgraded)
            summary = summary.model_copy(update={"config": upgraded})
        return summary, path, ProjectDatabase(path / "project.sqlite3", project_id)

    def update_config(self, project_id: str, config: ProjectConfig) -> ProjectSummary:
        self.registry.update_config(project_id, config)
        summary, _, _ = self.project(project_id)
        return summary

    def update_character(
        self, project_id: str, character_id: str, patch: CharacterPatch
    ) -> CharacterCard:
        _, project_dir, database = self.project(project_id)
        card = database.get_character(character_id)
        updates = patch.model_dump(exclude_none=True)
        updated = card.model_copy(update={**updates, "revision": card.revision + 1})
        database.upsert_character(updated)
        MarkdownMirror(project_dir, database).write_character(updated)
        self.registry.touch(project_id)
        return updated

    def update_script(self, project_id: str, chapter_id: str, plan: ChapterPlan) -> dict[str, int]:
        _, project_dir, database = self.project(project_id)
        if plan.chapter_id != chapter_id:
            raise ValueError("Chapter plan id does not match route chapter id")
        ordinal = database.replace_chapter_plan(chapter_id, plan)
        stale_jobs = database.mark_downstream_stale(ordinal)
        MarkdownMirror(project_dir, database).write_chapter(
            chapter_id, database.get_chapter_outputs(chapter_id)
        )
        self.registry.touch(project_id)
        return {"stale_jobs": stale_jobs}

    def export_package(self, project_id: str) -> Path:
        summary, project_dir, database = self.project(project_id)
        MarkdownMirror(project_dir, database).export_all(summary.config)
        exports = project_dir / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            json.dumps(
                {
                    "project": project_id,
                    "chapters": [
                        (chapter.id, chapter.content_revision, chapter.audio_revision)
                        for chapter in database.list_chapters()
                    ],
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:12]
        output = exports / f"{_safe_filename(summary.config.title)}-{digest}.zip"
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for root_name in ("mirror", "chapters"):
                root = project_dir / root_name
                if not root.exists():
                    continue
                for file_path in root.rglob("*"):
                    if file_path.is_file():
                        archive.write(file_path, file_path.relative_to(project_dir))
            archive.write(project_dir / "project.sqlite3", "project.sqlite3")
        return output

    def preview_mirror(self, project_id: str, relative_path: str) -> MirrorPreview:
        _, project_dir, database = self.project(project_id)
        return preview_file(project_dir, database, relative_path)

    def apply_mirror(
        self,
        project_id: str,
        relative_path: str,
        expected_sha256: str,
        *,
        confirmed: bool,
    ) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Explicit diff confirmation is required")
        summary, project_dir, database = self.project(project_id)
        preview = preview_file(project_dir, database, relative_path)
        if not preview.valid:
            raise ValueError("Mirror validation failed: " + "; ".join(preview.errors))
        if preview.sha256 != expected_sha256:
            raise ValueError("Mirror file changed after preview; preview it again")
        if not preview.changes:
            return {"revision": None, "stale_jobs": 0, "changes": 0}
        if preview.schema_id == "novelcast/character@1":
            character = CharacterCard.model_validate(preview.parsed)
            current = database.get_character(character.id)
            character = character.model_copy(update={"revision": current.revision + 1})
            database.upsert_character(character)
            narrative_fields = {
                change.path.split(".", 2)[1]
                for change in preview.changes
                if change.path.count(".") >= 1
            }
            narrative_change = bool(
                narrative_fields & {"aliases", "role", "description", "current_state"}
            )
            stale = database.mark_generated_chapters_stale() if narrative_change else 0
        elif preview.schema_id == "novelcast/chapter-script@1":
            plan = ChapterPlan.model_validate(preview.parsed)
            ordinal = database.replace_chapter_plan(plan.chapter_id, plan)
            stale = database.mark_downstream_stale(ordinal)
        elif preview.schema_id == "novelcast/story-bible@1":
            database.set_metadata("story_bible", preview.parsed)
            database.set_metadata(
                "analysis_revision",
                int(database.get_metadata("analysis_revision", 0)) + 1,
            )
            stale = database.mark_generated_chapters_stale()
        else:  # pragma: no cover - preview rejects unknown writable schemas
            raise ValueError(f"Unsupported mirror schema: {preview.schema_id}")
        revision = database.commit_external_revision(
            {
                "external_mirror": relative_path,
                "schema": preview.schema_id,
                "changes": [change.model_dump(mode="json") for change in preview.changes],
            },
            f"External mirror edit: {relative_path}",
        )
        MarkdownMirror(project_dir, database).export_all(summary.config)
        self.registry.touch(project_id)
        return {
            "revision": revision,
            "stale_jobs": stale,
            "changes": len(preview.changes),
        }


def _safe_filename(value: str) -> str:
    return (
        "".join("_" if character in '/\\:*?"<>|' else character for character in value).strip()
        or "NovelCast"
    )
