from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import sqlite_vec

from .schemas import (
    Chapter,
    CharacterCard,
    CharacterCardChange,
    Job,
    JobKind,
    JobStatus,
    ProjectConfig,
    ProjectSummary,
    SourceRef,
)

REGISTRY_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ready'
);
"""


PROJECT_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chapters (
    id TEXT PRIMARY KEY,
    ordinal INTEGER NOT NULL UNIQUE,
    title TEXT NOT NULL,
    source_text TEXT NOT NULL,
    summary TEXT,
    status TEXT NOT NULL DEFAULT 'imported',
    content_revision INTEGER NOT NULL DEFAULT 1,
    audio_revision INTEGER NOT NULL DEFAULT 0,
    plan_json TEXT,
    cue_sheet_json TEXT,
    continuity_json TEXT,
    memory_delta_json TEXT,
    retrieval_json TEXT
);
CREATE TABLE IF NOT EXISTS chapter_output_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chapter_id TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    content_revision INTEGER NOT NULL,
    audio_revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    plan_json TEXT,
    cue_sheet_json TEXT,
    continuity_json TEXT,
    memory_delta_json TEXT,
    retrieval_json TEXT,
    reason TEXT NOT NULL,
    archived_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chapter_output_revisions_chapter_idx
ON chapter_output_revisions(chapter_id, archived_at);
CREATE TABLE IF NOT EXISTS source_refs (
    id TEXT PRIMARY KEY,
    chapter_id TEXT NOT NULL REFERENCES chapters(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    source_file TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    UNIQUE(chapter_id, ordinal)
);
CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    card_json TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    chapter_id TEXT,
    scene_id TEXT,
    progress REAL NOT NULL DEFAULT 0,
    stage TEXT NOT NULL,
    detail_json TEXT,
    input_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    result_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS jobs_chapter_idx ON jobs(chapter_id, created_at);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    chapter_id TEXT,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS artifacts_cache_idx ON artifacts(kind, input_hash);
CREATE TABLE IF NOT EXISTS memory_revisions (
    revision INTEGER PRIMARY KEY AUTOINCREMENT,
    chapter_id TEXT,
    parent_revision INTEGER,
    delta_json TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by INTEGER
);
CREATE TABLE IF NOT EXISTS story_facts (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_json TEXT NOT NULL,
    valid_from_chapter INTEGER NOT NULL,
    valid_to_chapter INTEGER,
    evidence_refs_json TEXT NOT NULL,
    revision INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS story_threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    opened_chapter INTEGER NOT NULL,
    closed_chapter INTEGER,
    description TEXT NOT NULL,
    evidence_refs_json TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS source_fts USING fts5(
    ref_id UNINDEXED,
    chapter_id UNINDEXED,
    text,
    tokenize='unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS source_vec USING vec0(
    ref_id TEXT PRIMARY KEY,
    embedding FLOAT[1024]
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _dump(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load(value: str | None, default: Any = None) -> Any:
    return default if value is None else json.loads(value)


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


class Registry:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path) as connection:
            connection.executescript(REGISTRY_SCHEMA)

    def add(self, project_id: str, config: ProjectConfig, path: Path) -> ProjectSummary:
        now = _now()
        with connect(self.path) as connection:
            connection.execute(
                "INSERT INTO projects(id, config_json, path, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, _dump(config), str(path), now, now),
            )
        return ProjectSummary(id=project_id, config=config, created_at=now, updated_at=now)

    def list(self) -> list[ProjectSummary]:
        with connect(self.path) as connection:
            rows = connection.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        projects: list[ProjectSummary] = []
        for row in rows:
            database = ProjectDatabase(Path(row["path"]) / "project.sqlite3", row["id"])
            projects.append(
                ProjectSummary(
                    id=row["id"],
                    config=ProjectConfig.model_validate_json(row["config_json"]),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    chapter_count=database.chapter_count(),
                    status=row["status"],
                )
            )
        return projects

    def get(self, project_id: str) -> tuple[ProjectSummary, Path]:
        with connect(self.path) as connection:
            row = connection.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise KeyError(project_id)
        project_path = Path(row["path"])
        database = ProjectDatabase(project_path / "project.sqlite3", project_id)
        return (
            ProjectSummary(
                id=row["id"],
                config=ProjectConfig.model_validate_json(row["config_json"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                chapter_count=database.chapter_count(),
                status=row["status"],
            ),
            project_path,
        )

    def update_config(self, project_id: str, config: ProjectConfig) -> None:
        with connect(self.path) as connection:
            connection.execute(
                "UPDATE projects SET config_json=?, updated_at=? WHERE id=?",
                (_dump(config), _now(), project_id),
            )

    def touch(self, project_id: str) -> None:
        with connect(self.path) as connection:
            connection.execute("UPDATE projects SET updated_at=? WHERE id=?", (_now(), project_id))


class ProjectDatabase:
    def __init__(self, path: Path, project_id: str):
        self.path = path
        self.project_id = project_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path) as connection:
            connection.executescript(PROJECT_SCHEMA)
            self._migrate(connection)

    @staticmethod
    def _migrate(connection: sqlite3.Connection) -> None:
        memory_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(memory_revisions)")
        }
        if "status" not in memory_columns:
            connection.execute(
                "ALTER TABLE memory_revisions ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"
            )
        if "superseded_by" not in memory_columns:
            connection.execute("ALTER TABLE memory_revisions ADD COLUMN superseded_by INTEGER")
        chapter_columns = {row["name"] for row in connection.execute("PRAGMA table_info(chapters)")}
        if "retrieval_json" not in chapter_columns:
            connection.execute("ALTER TABLE chapters ADD COLUMN retrieval_json TEXT")
        job_columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
        if "detail_json" not in job_columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN detail_json TEXT")
        attribution_schema = connection.execute(
            "SELECT value_json FROM metadata WHERE key='attribution_schema_version'"
        ).fetchone()
        if attribution_schema is None:
            legacy_rows = connection.execute(
                "SELECT id, content_revision, audio_revision, status, plan_json, "
                "cue_sheet_json, continuity_json, memory_delta_json, retrieval_json "
                "FROM chapters WHERE plan_json IS NOT NULL OR cue_sheet_json IS NOT NULL "
                "OR continuity_json IS NOT NULL OR memory_delta_json IS NOT NULL "
                "OR retrieval_json IS NOT NULL"
            ).fetchall()
            archived_at = _now()
            for row in legacy_rows:
                connection.execute(
                    "INSERT INTO chapter_output_revisions("
                    "chapter_id, schema_version, content_revision, audio_revision, status, "
                    "plan_json, cue_sheet_json, continuity_json, memory_delta_json, "
                    "retrieval_json, reason, archived_at) "
                    "VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        row["id"],
                        row["content_revision"],
                        row["audio_revision"],
                        row["status"],
                        row["plan_json"],
                        row["cue_sheet_json"],
                        row["continuity_json"],
                        row["memory_delta_json"],
                        row["retrieval_json"],
                        "legacy-attribution-schema",
                        archived_at,
                    ),
                )
            if legacy_rows:
                chapter_ids = [row["id"] for row in legacy_rows]
                placeholders = ",".join("?" for _ in chapter_ids)
                connection.execute(
                    f"UPDATE chapters SET plan_json=NULL, cue_sheet_json=NULL, "
                    f"continuity_json=NULL, memory_delta_json=NULL, retrieval_json=NULL, "
                    f"status=CASE WHEN summary IS NULL THEN 'imported' ELSE 'analyzed' END "
                    f"WHERE id IN ({placeholders})",
                    chapter_ids,
                )
                connection.execute(
                    f"UPDATE jobs SET status='stale', stage='schema_upgraded', updated_at=? "
                    f"WHERE chapter_id IN ({placeholders}) "
                    f"AND status IN ('pending', 'running', 'waiting_review', 'succeeded')",
                    [archived_at, *chapter_ids],
                )
            connection.execute(
                "INSERT INTO metadata(key, value_json) VALUES ('attribution_schema_version', '2')"
            )

    def set_metadata(self, key: str, value: Any) -> None:
        with connect(self.path) as connection:
            connection.execute(
                "INSERT INTO metadata(key, value_json) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                (key, _dump(value)),
            )

    def get_metadata(self, key: str, default: Any = None) -> Any:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT value_json FROM metadata WHERE key=?", (key,)
            ).fetchone()
        return default if row is None else _load(row["value_json"])

    def insert_chapters(self, chapters: Sequence[Chapter]) -> None:
        with connect(self.path) as connection:
            for chapter in chapters:
                connection.execute(
                    "INSERT INTO chapters(id, ordinal, title, source_text, summary, status, "
                    "content_revision, audio_revision) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        chapter.id,
                        chapter.ordinal,
                        chapter.title,
                        chapter.source_text,
                        chapter.summary,
                        chapter.status,
                        chapter.content_revision,
                        chapter.audio_revision,
                    ),
                )
                for ref in chapter.source_refs:
                    connection.execute(
                        "INSERT INTO source_refs(id, chapter_id, ordinal, text, source_file, "
                        "start_offset, end_offset) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            ref.id,
                            ref.chapter_id,
                            ref.ordinal,
                            ref.text,
                            ref.source_file,
                            ref.start_offset,
                            ref.end_offset,
                        ),
                    )
                    connection.execute(
                        "INSERT INTO source_fts(ref_id, chapter_id, text) VALUES (?, ?, ?)",
                        (ref.id, ref.chapter_id, ref.text),
                    )

    def chapter_count(self) -> int:
        with connect(self.path) as connection:
            return int(connection.execute("SELECT COUNT(*) FROM chapters").fetchone()[0])

    def list_chapters(self) -> list[Chapter]:
        with connect(self.path) as connection:
            rows = connection.execute("SELECT * FROM chapters ORDER BY ordinal").fetchall()
            refs = connection.execute(
                "SELECT * FROM source_refs ORDER BY chapter_id, ordinal"
            ).fetchall()
        refs_by_chapter: dict[str, list[SourceRef]] = {}
        for row in refs:
            refs_by_chapter.setdefault(row["chapter_id"], []).append(SourceRef(**dict(row)))
        return [self._chapter_from_row(row, refs_by_chapter.get(row["id"], [])) for row in rows]

    def get_chapter(self, chapter_id: str) -> Chapter:
        with connect(self.path) as connection:
            row = connection.execute("SELECT * FROM chapters WHERE id=?", (chapter_id,)).fetchone()
            refs = connection.execute(
                "SELECT * FROM source_refs WHERE chapter_id=? ORDER BY ordinal",
                (chapter_id,),
            ).fetchall()
        if row is None:
            raise KeyError(chapter_id)
        return self._chapter_from_row(row, [SourceRef(**dict(ref)) for ref in refs])

    @staticmethod
    def _chapter_from_row(row: sqlite3.Row, refs: list[SourceRef]) -> Chapter:
        return Chapter(
            id=row["id"],
            ordinal=row["ordinal"],
            title=row["title"],
            source_text=row["source_text"],
            summary=row["summary"],
            status=row["status"],
            content_revision=row["content_revision"],
            audio_revision=row["audio_revision"],
            source_refs=refs,
        )

    def update_chapter_summary(self, chapter_id: str, summary: str) -> None:
        with connect(self.path) as connection:
            connection.execute(
                "UPDATE chapters SET summary=?, status='analyzed' WHERE id=?",
                (summary, chapter_id),
            )

    def save_chapter_outputs(
        self,
        chapter_id: str,
        *,
        plan: Any | None = None,
        cue_sheet: Any | None = None,
        continuity: Any | None = None,
        memory_delta: Any | None = None,
        retrieval: Any | None = None,
        status: str | None = None,
        audio_revision_increment: bool = False,
    ) -> None:
        assignments: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("plan_json", plan),
            ("cue_sheet_json", cue_sheet),
            ("continuity_json", continuity),
            ("memory_delta_json", memory_delta),
            ("retrieval_json", retrieval),
        ):
            if value is not None:
                assignments.append(f"{column}=?")
                values.append(_dump(value))
        if status is not None:
            assignments.append("status=?")
            values.append(status)
        if audio_revision_increment:
            assignments.append("audio_revision=audio_revision+1")
        if not assignments:
            return
        values.append(chapter_id)
        with connect(self.path) as connection:
            connection.execute(f"UPDATE chapters SET {', '.join(assignments)} WHERE id=?", values)

    def archive_chapter_outputs(self, chapter_id: str, reason: str) -> bool:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT content_revision, audio_revision, status, plan_json, cue_sheet_json, "
                "continuity_json, memory_delta_json, retrieval_json FROM chapters WHERE id=?",
                (chapter_id,),
            ).fetchone()
            if row is None:
                raise KeyError(chapter_id)
            output_columns = (
                "plan_json",
                "cue_sheet_json",
                "continuity_json",
                "memory_delta_json",
                "retrieval_json",
            )
            if not any(row[column] is not None for column in output_columns):
                return False
            connection.execute(
                "INSERT INTO chapter_output_revisions("
                "chapter_id, schema_version, content_revision, audio_revision, status, "
                "plan_json, cue_sheet_json, continuity_json, memory_delta_json, "
                "retrieval_json, reason, archived_at) "
                "VALUES (?, 2, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chapter_id,
                    row["content_revision"],
                    row["audio_revision"],
                    row["status"],
                    row["plan_json"],
                    row["cue_sheet_json"],
                    row["continuity_json"],
                    row["memory_delta_json"],
                    row["retrieval_json"],
                    reason,
                    _now(),
                ),
            )
            return True

    def replace_generated_script(
        self,
        chapter_id: str,
        *,
        plan: Any,
        continuity: Any,
        memory_delta: Any,
        retrieval: Any,
        status: str,
        increment_revision: bool,
    ) -> None:
        with connect(self.path) as connection:
            cursor = connection.execute(
                "UPDATE chapters SET plan_json=?, continuity_json=?, memory_delta_json=?, "
                "retrieval_json=?, cue_sheet_json=NULL, status=?, "
                "content_revision=content_revision+? WHERE id=?",
                (
                    _dump(plan),
                    _dump(continuity),
                    _dump(memory_delta),
                    _dump(retrieval),
                    status,
                    1 if increment_revision else 0,
                    chapter_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(chapter_id)

    def replace_chapter_plan(self, chapter_id: str, plan: Any) -> int:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT ordinal FROM chapters WHERE id=?", (chapter_id,)
            ).fetchone()
            if row is None:
                raise KeyError(chapter_id)
            connection.execute(
                "UPDATE chapters SET plan_json=?, content_revision=content_revision+1, "
                "status='scripted' WHERE id=?",
                (_dump(plan), chapter_id),
            )
            revision_rows = connection.execute(
                "SELECT revision FROM memory_revisions WHERE chapter_id=? AND status='active'",
                (chapter_id,),
            ).fetchall()
            revisions = [row["revision"] for row in revision_rows]
            if revisions:
                placeholders = ",".join("?" for _ in revisions)
                connection.execute(
                    "UPDATE memory_revisions SET status='stale' "
                    "WHERE chapter_id=? AND status='active'",
                    (chapter_id,),
                )
                connection.execute(
                    f"UPDATE story_facts SET valid_to_chapter=? WHERE revision IN ({placeholders}) "
                    "AND valid_to_chapter IS NULL",
                    [max(0, int(row["ordinal"]) - 1), *revisions],
                )
                self._rebuild_character_states(connection)
            return int(row["ordinal"])

    def get_chapter_outputs(self, chapter_id: str) -> dict[str, Any]:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT plan_json, cue_sheet_json, continuity_json, memory_delta_json, "
                "retrieval_json "
                "FROM chapters WHERE id=?",
                (chapter_id,),
            ).fetchone()
        if row is None:
            raise KeyError(chapter_id)
        return {
            "plan": _load(row["plan_json"]),
            "cue_sheet": _load(row["cue_sheet_json"]),
            "continuity": _load(row["continuity_json"]),
            "memory_delta": _load(row["memory_delta_json"]),
            "retrieval": _load(row["retrieval_json"]),
        }

    def upsert_character(self, card: CharacterCard) -> None:
        with connect(self.path) as connection:
            connection.execute(
                "INSERT INTO characters(id, name, card_json, revision, updated_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, "
                "card_json=excluded.card_json, revision=excluded.revision, "
                "updated_at=excluded.updated_at",
                (card.id, card.name, _dump(card), card.revision, _now()),
            )

    def replace_characters(self, cards: Sequence[CharacterCard]) -> None:
        updated_at = _now()
        with connect(self.path) as connection:
            connection.execute("DELETE FROM characters")
            connection.executemany(
                "INSERT INTO characters(id, name, card_json, revision, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [(card.id, card.name, _dump(card), card.revision, updated_at) for card in cards],
            )

    def list_characters(self) -> list[CharacterCard]:
        with connect(self.path) as connection:
            rows = connection.execute("SELECT card_json FROM characters ORDER BY name").fetchall()
        return [CharacterCard.model_validate_json(row["card_json"]) for row in rows]

    def get_character(self, character_id: str) -> CharacterCard:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT card_json FROM characters WHERE id=?", (character_id,)
            ).fetchone()
        if row is None:
            raise KeyError(character_id)
        return CharacterCard.model_validate_json(row["card_json"])

    def create_job(self, job: Job) -> None:
        with connect(self.path) as connection:
            connection.execute(
                "INSERT INTO jobs(id, kind, status, chapter_id, scene_id, progress, stage, "
                "detail_json, input_hash, payload_json, result_json, error, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job.id,
                    job.kind.value,
                    job.status.value,
                    job.chapter_id,
                    job.scene_id,
                    job.progress,
                    job.stage,
                    _dump(job.detail) if job.detail is not None else None,
                    job.input_hash,
                    _dump(job.payload),
                    _dump(job.result) if job.result is not None else None,
                    job.error,
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                ),
            )

    def list_jobs(self, limit: int = 100) -> list[Job]:
        with connect(self.path) as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._job_from_row(row) for row in rows]

    def get_job(self, job_id: str) -> Job:
        with connect(self.path) as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._job_from_row(row)

    def next_pending_job(self) -> Job | None:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE status='pending' ORDER BY created_at LIMIT 1"
            ).fetchone()
        return None if row is None else self._job_from_row(row)

    def find_cached_job(self, kind: JobKind, input_hash: str) -> Job | None:
        with connect(self.path) as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE kind=? AND input_hash=? AND status='succeeded' "
                "ORDER BY updated_at DESC LIMIT 1",
                (kind.value, input_hash),
            ).fetchone()
        return None if row is None else self._job_from_row(row)

    def update_job(self, job_id: str, **changes: Any) -> Job:
        allowed = {"status", "progress", "stage", "detail", "result", "error"}
        unknown = changes.keys() - allowed
        if unknown:
            raise ValueError(f"Unsupported job fields: {sorted(unknown)}")
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in changes.items():
            column = {"result": "result_json", "detail": "detail_json"}.get(key, key)
            if key == "status" and isinstance(value, JobStatus):
                value = value.value
            if key == "result" and value is not None:
                value = _dump(value)
            if key == "detail" and value is not None:
                value = _dump(value)
            assignments.append(f"{column}=?")
            values.append(value)
        assignments.append("updated_at=?")
        values.append(_now())
        values.append(job_id)
        with connect(self.path) as connection:
            connection.execute(f"UPDATE jobs SET {', '.join(assignments)} WHERE id=?", values)
        return self.get_job(job_id)

    def recover_interrupted_jobs(self) -> int:
        with connect(self.path) as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status='pending', stage='recovered', updated_at=? "
                "WHERE status='running'",
                (_now(),),
            )
        return cursor.rowcount

    def mark_downstream_stale(self, chapter_ordinal: int) -> int:
        with connect(self.path) as connection:
            chapter_rows = connection.execute(
                "SELECT id FROM chapters WHERE ordinal>?", (chapter_ordinal,)
            ).fetchall()
            chapter_ids = [row["id"] for row in chapter_rows]
            if not chapter_ids:
                return 0
            placeholders = ",".join("?" for _ in chapter_ids)
            connection.execute(
                f"UPDATE chapters SET status='stale' WHERE id IN ({placeholders})", chapter_ids
            )
            revision_rows = connection.execute(
                f"SELECT revision FROM memory_revisions WHERE chapter_id IN ({placeholders}) "
                "AND status='active'",
                chapter_ids,
            ).fetchall()
            revisions = [row["revision"] for row in revision_rows]
            if revisions:
                revision_placeholders = ",".join("?" for _ in revisions)
                connection.execute(
                    f"UPDATE memory_revisions SET status='stale' WHERE revision IN "
                    f"({revision_placeholders})",
                    revisions,
                )
                connection.execute(
                    f"UPDATE story_facts SET valid_to_chapter=? WHERE revision IN "
                    f"({revision_placeholders}) AND valid_to_chapter IS NULL",
                    [chapter_ordinal, *revisions],
                )
                self._rebuild_character_states(connection)
            cursor = connection.execute(
                f"UPDATE jobs SET status='stale', updated_at=? WHERE chapter_id IN "
                f"({placeholders}) AND status IN ('succeeded', 'waiting_review')",
                [_now(), *chapter_ids],
            )
        return cursor.rowcount

    def _job_from_row(self, row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            project_id=self.project_id,
            kind=JobKind(row["kind"]),
            status=JobStatus(row["status"]),
            chapter_id=row["chapter_id"],
            scene_id=row["scene_id"],
            progress=row["progress"],
            stage=row["stage"],
            detail=_load(row["detail_json"]),
            input_hash=row["input_hash"],
            payload=_load(row["payload_json"], {}),
            result=_load(row["result_json"]),
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def search_sources(
        self, query: str, limit: int = 8, *, before_ordinal: int | None = None
    ) -> list[dict[str, Any]]:
        safe_query = " ".join(token for token in query.replace('"', " ").split() if token)
        if not safe_query:
            return []
        with connect(self.path) as connection:
            try:
                rows = connection.execute(
                    "SELECT f.ref_id, f.chapter_id, f.text, c.ordinal AS chapter_ordinal, "
                    "c.title AS chapter_title, bm25(source_fts) AS score "
                    "FROM source_fts AS f JOIN chapters AS c ON c.id=f.chapter_id "
                    "WHERE source_fts MATCH ? AND (? IS NULL OR c.ordinal < ?) "
                    "ORDER BY score LIMIT ?",
                    (safe_query, before_ordinal, before_ordinal, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = connection.execute(
                    "SELECT r.id AS ref_id, r.chapter_id, r.text, "
                    "c.ordinal AS chapter_ordinal, c.title AS chapter_title, 0 AS score "
                    "FROM source_refs AS r JOIN chapters AS c ON c.id=r.chapter_id "
                    "WHERE instr(lower(r.text), lower(?)) > 0 "
                    "AND (? IS NULL OR c.ordinal < ?) LIMIT ?",
                    (query, before_ordinal, before_ordinal, limit),
                ).fetchall()
        return [dict(row) for row in rows]

    def grep_sources(
        self,
        queries: Sequence[str],
        *,
        before_ordinal: int | None = None,
        limit_per_query: int = 6,
        order: Literal["recent", "earliest"] = "recent",
    ) -> list[dict[str, Any]]:
        """Run bounded fixed-string probes and preserve the probe behind every hit.

        This is the runtime's grep-style tool. It deliberately accepts neither paths nor
        regular expressions, so an agent can choose search terms without gaining arbitrary
        filesystem access.
        """
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in queries[:8]:
            query = " ".join(str(raw).split())[:120]
            key = query.casefold()
            if query and key not in seen:
                cleaned.append(query)
                seen.add(key)
        if not cleaned:
            return []
        bounded_limit = min(max(limit_per_query, 1), 20)
        order_sql = "ASC" if order == "earliest" else "DESC"
        hits: list[dict[str, Any]] = []
        with connect(self.path) as connection:
            for query in cleaned:
                rows = connection.execute(
                    "SELECT r.id AS ref_id, r.chapter_id, r.text, "
                    "c.ordinal AS chapter_ordinal, c.title AS chapter_title, "
                    "instr(lower(r.text), lower(?)) AS match_offset "
                    "FROM source_refs AS r JOIN chapters AS c ON c.id=r.chapter_id "
                    "WHERE instr(lower(r.text), lower(?)) > 0 "
                    "AND (? IS NULL OR c.ordinal < ?) "
                    f"ORDER BY c.ordinal {order_sql}, r.ordinal LIMIT ?",
                    (query, query, before_ordinal, before_ordinal, bounded_limit),
                ).fetchall()
                for rank, row in enumerate(rows, start=1):
                    hit = dict(row)
                    hit["query"] = query
                    hit["score"] = 1.0 / rank
                    hits.append(hit)
        return hits

    def store_embeddings(self, refs: Sequence[SourceRef], vectors: Sequence[list[float]]) -> None:
        if len(refs) != len(vectors):
            raise ValueError("Embedding count does not match source reference count")
        with connect(self.path) as connection:
            for ref, vector in zip(refs, vectors, strict=True):
                if len(vector) != 1024:
                    raise ValueError(f"Expected 1024-dimensional embedding, got {len(vector)}")
                connection.execute("DELETE FROM source_vec WHERE ref_id=?", (ref.id,))
                connection.execute(
                    "INSERT INTO source_vec(ref_id, embedding) VALUES (?, ?)",
                    (ref.id, json.dumps(vector)),
                )

    def embedded_ref_ids(self) -> set[str]:
        with connect(self.path) as connection:
            rows = connection.execute("SELECT ref_id FROM source_vec").fetchall()
        return {str(row["ref_id"]) for row in rows}

    def supersede_review_jobs(
        self, kind: JobKind, chapter_id: str | None, *, excluding_job_id: str
    ) -> None:
        if chapter_id is None:
            return
        with connect(self.path) as connection:
            connection.execute(
                "UPDATE jobs SET status='stale', stage='superseded', updated_at=? "
                "WHERE kind=? AND chapter_id=? AND id<>? "
                "AND status IN ('waiting_review', 'succeeded')",
                (_now(), kind.value, chapter_id, excluding_job_id),
            )

    def search_hybrid(
        self,
        query: str,
        query_vector: list[float],
        limit: int = 8,
        *,
        before_ordinal: int | None = None,
    ) -> list[dict[str, Any]]:
        if len(query_vector) != 1024:
            raise ValueError("Hybrid search requires a 1024-dimensional query embedding")
        candidate_limit = max(limit * 12, 100)
        keyword = self.search_sources(query, candidate_limit, before_ordinal=before_ordinal)
        with connect(self.path) as connection:
            try:
                dense_rows = connection.execute(
                    "SELECT ref_id, distance FROM source_vec WHERE embedding MATCH ? AND k=? "
                    "ORDER BY distance",
                    (json.dumps(query_vector), candidate_limit),
                ).fetchall()
            except sqlite3.OperationalError:
                dense_rows = []
            ref_ids = {row["ref_id"] for row in dense_rows} | {row["ref_id"] for row in keyword}
            if not ref_ids:
                return []
            placeholders = ",".join("?" for _ in ref_ids)
            source_rows = connection.execute(
                f"SELECT r.id, r.chapter_id, r.text, c.ordinal AS chapter_ordinal, "
                f"c.title AS chapter_title FROM source_refs AS r "
                f"JOIN chapters AS c ON c.id=r.chapter_id WHERE r.id IN ({placeholders}) "
                "AND (? IS NULL OR c.ordinal < ?)",
                [*ref_ids, before_ordinal, before_ordinal],
            ).fetchall()
        sources = {row["id"]: dict(row) for row in source_rows}
        scores: dict[str, float] = {}
        for rank, row in enumerate(keyword, start=1):
            scores[row["ref_id"]] = scores.get(row["ref_id"], 0) + 0.55 / (60 + rank)
        for rank, row in enumerate(dense_rows, start=1):
            scores[row["ref_id"]] = scores.get(row["ref_id"], 0) + 0.45 / (60 + rank)
        ranked = sorted(scores, key=lambda ref_id: scores[ref_id], reverse=True)[:limit]
        return [
            {
                "ref_id": ref_id,
                "chapter_id": sources[ref_id]["chapter_id"],
                "chapter_ordinal": sources[ref_id]["chapter_ordinal"],
                "chapter_title": sources[ref_id]["chapter_title"],
                "text": sources[ref_id]["text"],
                "score": scores[ref_id],
            }
            for ref_id in ranked
            if ref_id in sources
        ]

    def commit_memory(self, chapter_id: str, delta: Any, note: str) -> int:
        delta_data = delta.model_dump(mode="json") if hasattr(delta, "model_dump") else delta
        with connect(self.path) as connection:
            parent = connection.execute("SELECT MAX(revision) FROM memory_revisions").fetchone()[0]
            chapter_row = connection.execute(
                "SELECT ordinal FROM chapters WHERE id=?", (chapter_id,)
            ).fetchone()
            if chapter_row is None:
                raise KeyError(chapter_id)
            chapter_ordinal = int(chapter_row["ordinal"])
            cursor = connection.execute(
                "INSERT INTO memory_revisions(chapter_id, parent_revision, delta_json, note, "
                "created_at) VALUES (?, ?, ?, ?, ?)",
                (chapter_id, parent, _dump(delta_data), note, _now()),
            )
            revision = int(cursor.lastrowid)
            connection.execute(
                "UPDATE memory_revisions SET status='superseded', superseded_by=? "
                "WHERE chapter_id=? AND revision<>? AND status='active'",
                (revision, chapter_id, revision),
            )
            self._apply_memory_delta(
                connection, delta_data, chapter_ordinal=chapter_ordinal, revision=revision
            )
            self._rebuild_character_states(connection)
            connection.execute("UPDATE chapters SET status='approved' WHERE id=?", (chapter_id,))
        return revision

    @staticmethod
    def _apply_memory_delta(
        connection: sqlite3.Connection,
        delta: dict[str, Any],
        *,
        chapter_ordinal: int,
        revision: int,
    ) -> None:
        for value in delta.get("character_card_changes", []):
            change = CharacterCardChange.model_validate(value)
            if change.proposed_card.id != change.character_id:
                raise ValueError("Character card change id does not match proposed card")
            row = connection.execute(
                "SELECT card_json, revision FROM characters WHERE id=?",
                (change.character_id,),
            ).fetchone()
            if change.action == "add":
                if row is not None:
                    current = CharacterCard.model_validate_json(row["card_json"])
                    if current == change.proposed_card:
                        continue
                    raise ValueError(
                        f"Character card {change.character_id} already exists; review again"
                    )
                connection.execute(
                    "INSERT INTO characters(id, name, card_json, revision, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        change.character_id,
                        change.proposed_card.name,
                        _dump(change.proposed_card),
                        change.proposed_card.revision,
                        _now(),
                    ),
                )
                continue
            if row is None:
                raise ValueError(
                    f"Character card {change.character_id} no longer exists; review again"
                )
            current_revision = int(row["revision"])
            if current_revision != change.base_revision:
                current = CharacterCard.model_validate_json(row["card_json"])
                if current == change.proposed_card:
                    continue
                raise ValueError(
                    f"Character card {change.character_id} changed after review "
                    f"({current_revision} != {change.base_revision})"
                )
            connection.execute(
                "UPDATE characters SET name=?, card_json=?, revision=?, updated_at=? WHERE id=?",
                (
                    change.proposed_card.name,
                    _dump(change.proposed_card),
                    change.proposed_card.revision,
                    _now(),
                    change.character_id,
                ),
            )

        facts = [*delta.get("facts_added", []), *delta.get("facts_changed", [])]
        facts.extend(
            {
                "kind": "timeline",
                "subject": f"chapter:{chapter_ordinal}",
                "predicate": "event",
                "value": event,
                "evidence_refs": event.get("evidence_refs", []),
            }
            for event in delta.get("timeline_events", [])
        )
        for fact in facts:
            subject = str(fact.get("subject", "story"))
            predicate = str(fact.get("predicate", fact.get("kind", "fact")))
            value = fact.get("value", fact.get("object", fact))
            evidence = fact.get("evidence_refs", [])
            fact_id = (
                "fact_"
                + hashlib.sha256(
                    f"{revision}:{subject}:{predicate}:{_dump(value)}".encode()
                ).hexdigest()[:20]
            )
            connection.execute(
                "INSERT INTO story_facts(id, kind, subject, predicate, object_json, "
                "valid_from_chapter, valid_to_chapter, evidence_refs_json, revision) "
                "VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                (
                    fact_id,
                    str(fact.get("kind", "fact")),
                    subject,
                    predicate,
                    _dump(value),
                    chapter_ordinal,
                    _dump(evidence),
                    revision,
                ),
            )
        for thread in delta.get("threads_opened", []):
            thread_id = str(
                thread.get("id")
                or "thread_" + hashlib.sha256(_dump(thread).encode()).hexdigest()[:16]
            )
            connection.execute(
                "INSERT INTO story_threads(id, title, status, opened_chapter, closed_chapter, "
                "description, evidence_refs_json) VALUES (?, ?, 'open', ?, NULL, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, status='open', "
                "description=excluded.description, evidence_refs_json=excluded.evidence_refs_json",
                (
                    thread_id,
                    str(thread.get("title", thread_id)),
                    chapter_ordinal,
                    str(thread.get("description", "")),
                    _dump(thread.get("evidence_refs", [])),
                ),
            )
        for thread_id in delta.get("threads_closed", []):
            connection.execute(
                "UPDATE story_threads SET status='closed', closed_chapter=? WHERE id=?",
                (chapter_ordinal, thread_id),
            )
        for character_id, updates in delta.get("character_updates", {}).items():
            row = connection.execute(
                "SELECT card_json FROM characters WHERE id=?", (character_id,)
            ).fetchone()
            if row is None:
                continue
            card = CharacterCard.model_validate_json(row["card_json"])
            card = card.model_copy(
                update={
                    "current_state": {**card.current_state, **updates},
                    "revision": card.revision + 1,
                }
            )
            connection.execute(
                "UPDATE characters SET card_json=?, revision=?, updated_at=? WHERE id=?",
                (_dump(card), card.revision, _now(), character_id),
            )

    @staticmethod
    def _rebuild_character_states(connection: sqlite3.Connection) -> None:
        revision_rows = connection.execute(
            "SELECT memory_revisions.delta_json, memory_revisions.status, chapters.ordinal "
            "FROM memory_revisions LEFT JOIN chapters "
            "ON chapters.id=memory_revisions.chapter_id ORDER BY memory_revisions.revision"
        ).fetchall()
        generated_keys: dict[str, set[str]] = {}
        active_updates: dict[str, dict[str, Any]] = {}
        for revision_row in revision_rows:
            delta = _load(revision_row["delta_json"], {})
            for character_id, updates in delta.get("character_updates", {}).items():
                generated_keys.setdefault(character_id, set()).update(updates)
                if revision_row["status"] == "active":
                    active_updates.setdefault(character_id, {}).update(updates)
        for row in connection.execute("SELECT id, card_json FROM characters").fetchall():
            card = CharacterCard.model_validate_json(row["card_json"])
            keys = generated_keys.get(card.id, set())
            base = {key: value for key, value in card.current_state.items() if key not in keys}
            state = {**base, **active_updates.get(card.id, {})}
            if state == card.current_state:
                continue
            card = card.model_copy(update={"current_state": state, "revision": card.revision + 1})
            connection.execute(
                "UPDATE characters SET card_json=?, revision=?, updated_at=? WHERE id=?",
                (_dump(card), card.revision, _now(), card.id),
            )
        connection.execute("DELETE FROM story_threads")
        for revision_row in revision_rows:
            if revision_row["status"] != "active":
                continue
            delta = _load(revision_row["delta_json"], {})
            ordinal = int(revision_row["ordinal"] or 0)
            for thread in delta.get("threads_opened", []):
                thread_id = str(
                    thread.get("id")
                    or "thread_" + hashlib.sha256(_dump(thread).encode()).hexdigest()[:16]
                )
                connection.execute(
                    "INSERT INTO story_threads(id, title, status, opened_chapter, "
                    "closed_chapter, description, evidence_refs_json) "
                    "VALUES (?, ?, 'open', ?, NULL, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                    "title=excluded.title, status='open', description=excluded.description, "
                    "evidence_refs_json=excluded.evidence_refs_json",
                    (
                        thread_id,
                        str(thread.get("title", thread_id)),
                        ordinal,
                        str(thread.get("description", "")),
                        _dump(thread.get("evidence_refs", [])),
                    ),
                )
            for thread_id in delta.get("threads_closed", []):
                connection.execute(
                    "UPDATE story_threads SET status='closed', closed_chapter=? WHERE id=?",
                    (ordinal, thread_id),
                )

    def commit_external_revision(self, delta: Any, note: str) -> int:
        with connect(self.path) as connection:
            parent = connection.execute("SELECT MAX(revision) FROM memory_revisions").fetchone()[0]
            cursor = connection.execute(
                "INSERT INTO memory_revisions(chapter_id, parent_revision, delta_json, note, "
                "created_at) VALUES (NULL, ?, ?, ?, ?)",
                (parent, _dump(delta), note, _now()),
            )
        return int(cursor.lastrowid)

    def mark_generated_chapters_stale(self) -> int:
        with connect(self.path) as connection:
            rows = connection.execute(
                "SELECT id FROM chapters WHERE status IN ('scripted', 'rendered', 'approved')"
            ).fetchall()
            chapter_ids = [row["id"] for row in rows]
            if not chapter_ids:
                return 0
            placeholders = ",".join("?" for _ in chapter_ids)
            connection.execute(
                f"UPDATE chapters SET status='stale' WHERE id IN ({placeholders})",
                chapter_ids,
            )
            revision_rows = connection.execute(
                f"SELECT revision FROM memory_revisions WHERE chapter_id IN ({placeholders}) "
                "AND status='active'",
                chapter_ids,
            ).fetchall()
            revisions = [row["revision"] for row in revision_rows]
            if revisions:
                revision_placeholders = ",".join("?" for _ in revisions)
                connection.execute(
                    f"UPDATE memory_revisions SET status='stale' WHERE revision IN "
                    f"({revision_placeholders})",
                    revisions,
                )
                connection.execute(
                    f"UPDATE story_facts SET valid_to_chapter=0 WHERE revision IN "
                    f"({revision_placeholders}) AND valid_to_chapter IS NULL",
                    revisions,
                )
                self._rebuild_character_states(connection)
            cursor = connection.execute(
                f"UPDATE jobs SET status='stale', updated_at=? WHERE chapter_id IN "
                f"({placeholders}) AND status IN ('succeeded', 'waiting_review')",
                [_now(), *chapter_ids],
            )
        return cursor.rowcount

    def memory_revisions(self) -> list[dict[str, Any]]:
        with connect(self.path) as connection:
            rows = connection.execute("SELECT * FROM memory_revisions ORDER BY revision").fetchall()
        return [
            {
                **dict(row),
                "delta": _load(row["delta_json"], {}),
            }
            for row in rows
        ]

    def active_memory_revisions(self, limit: int = 50) -> list[dict[str, Any]]:
        with connect(self.path) as connection:
            rows = connection.execute(
                "SELECT * FROM memory_revisions WHERE status='active' "
                "ORDER BY revision DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{**dict(row), "delta": _load(row["delta_json"], {})} for row in reversed(rows)]

    def story_context(self, chapter_ordinal: int, limit: int = 80) -> dict[str, Any]:
        with connect(self.path) as connection:
            facts = connection.execute(
                "SELECT kind, subject, predicate, object_json, evidence_refs_json, "
                "valid_from_chapter FROM story_facts WHERE valid_from_chapter<=? "
                "AND (valid_to_chapter IS NULL OR valid_to_chapter>=?) "
                "ORDER BY valid_from_chapter DESC LIMIT ?",
                (chapter_ordinal, chapter_ordinal, limit),
            ).fetchall()
            threads = connection.execute(
                "SELECT * FROM story_threads WHERE status='open' ORDER BY opened_chapter DESC"
            ).fetchall()
        return {
            "facts": [
                {
                    "kind": row["kind"],
                    "subject": row["subject"],
                    "predicate": row["predicate"],
                    "object": _load(row["object_json"]),
                    "evidence_refs": _load(row["evidence_refs_json"], []),
                    "valid_from_chapter": row["valid_from_chapter"],
                }
                for row in facts
            ],
            "open_threads": [
                {
                    **dict(row),
                    "evidence_refs": _load(row["evidence_refs_json"], []),
                }
                for row in threads
            ],
        }
