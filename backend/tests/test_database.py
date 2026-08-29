from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from novelcast.db import ProjectDatabase
from novelcast.ingest import split_chapters
from novelcast.providers.fake import FakeEmbeddingProvider, FakeLlmProvider
from novelcast.retrieval import AgentEvidenceRetriever
from novelcast.schemas import (
    CharacterCard,
    CharacterCardChange,
    GenerationProgressEvent,
    Job,
    JobKind,
    JobStatus,
    MemoryDelta,
)


def make_job(project_id: str, job_id: str, chapter_id: str, status: JobStatus) -> Job:
    return Job(
        id=job_id,
        project_id=project_id,
        kind=JobKind.GENERATE_CHAPTER,
        status=status,
        chapter_id=chapter_id,
        input_hash=job_id,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


def test_running_jobs_recover_to_pending(tmp_path: Path) -> None:
    database = ProjectDatabase(tmp_path / "project.sqlite3", "project-a")
    database.create_job(make_job("project-a", "job-a", "chapter-a", JobStatus.RUNNING))
    assert database.recover_interrupted_jobs() == 1
    recovered = database.get_job("job-a")
    assert recovered.project_id == "project-a"
    assert recovered.status == JobStatus.PENDING
    assert recovered.stage == "recovered"


def test_job_progress_detail_round_trips_from_sqlite(tmp_path: Path) -> None:
    database = ProjectDatabase(tmp_path / "project.sqlite3", "project-a")
    database.create_job(make_job("project-a", "job-detail", "chapter-a", JobStatus.RUNNING))
    event = GenerationProgressEvent(
        phase="music_generation",
        message="配乐段 1/4 · 正在生成",
        current=1,
        total=4,
        elapsed_seconds=54.9,
        retry=0,
        metadata={"duration_ms": 120_000},
    )

    database.update_job("job-detail", detail=event)

    loaded = database.get_job("job-detail")
    listed = database.list_jobs()[0]
    assert loaded.detail is not None
    assert loaded.detail.elapsed_seconds == 54.9
    assert listed.detail is not None
    assert listed.detail.current == 1
    assert listed.detail.total == 4


def test_legacy_attribution_outputs_are_archived_and_invalidated(tmp_path: Path) -> None:
    path = tmp_path / "legacy.sqlite3"
    database = ProjectDatabase(path, "project-legacy")
    chapter = split_chapters(
        "第1章\n\n雨落在旧车站。",
        project_id="project-legacy",
        source_label="book.txt",
        fallback_title="旧归因",
    )[0]
    database.insert_chapters([chapter])
    database.update_chapter_summary(chapter.id, "旧车站的雨夜。")
    database.save_chapter_outputs(
        chapter.id,
        plan={"legacy": True},
        continuity={"passed": True},
        status="scripted",
    )
    database.create_job(
        make_job("project-legacy", "job-legacy", chapter.id, JobStatus.WAITING_REVIEW)
    )
    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM metadata WHERE key='attribution_schema_version'")

    migrated = ProjectDatabase(path, "project-legacy")

    assert migrated.get_chapter_outputs(chapter.id) == {
        "plan": None,
        "cue_sheet": None,
        "continuity": None,
        "memory_delta": None,
        "retrieval": None,
    }
    assert migrated.get_chapter(chapter.id).status == "analyzed"
    assert migrated.get_job("job-legacy").status == JobStatus.STALE
    with sqlite3.connect(path) as connection:
        archived = connection.execute(
            "SELECT schema_version, plan_json, reason FROM chapter_output_revisions "
            "WHERE chapter_id=?",
            (chapter.id,),
        ).fetchone()
        marker = connection.execute(
            "SELECT value_json FROM metadata WHERE key='attribution_schema_version'"
        ).fetchone()
    assert archived == (1, '{"legacy":true}', "legacy-attribution-schema")
    assert marker == ("2",)


def test_regenerated_script_archives_previous_revision_and_clears_audio(tmp_path: Path) -> None:
    path = tmp_path / "revisions.sqlite3"
    database = ProjectDatabase(path, "project-revisions")
    chapter = split_chapters(
        "第1章\n\n雨落在旧车站。",
        project_id="project-revisions",
        source_label="book.txt",
        fallback_title="章节版本",
    )[0]
    database.insert_chapters([chapter])
    database.save_chapter_outputs(
        chapter.id,
        plan={"revision": 1},
        cue_sheet={"master_path": "chapters/0001/revisions/old/master.wav"},
        continuity={"passed": True},
        memory_delta={"facts_added": []},
        retrieval={"strategy": "agent-probes"},
        status="rendered",
        audio_revision_increment=True,
    )

    assert database.archive_chapter_outputs(chapter.id, "regenerate-script:test")
    database.replace_generated_script(
        chapter.id,
        plan={"revision": 2},
        continuity={"passed": True},
        memory_delta={"facts_added": []},
        retrieval={"strategy": "agent-probes-v2"},
        status="scripted",
        increment_revision=True,
    )

    outputs = database.get_chapter_outputs(chapter.id)
    assert outputs["plan"] == {"revision": 2}
    assert outputs["cue_sheet"] is None
    assert database.get_chapter(chapter.id).content_revision == 2
    with sqlite3.connect(path) as connection:
        archived = connection.execute(
            "SELECT schema_version, content_revision, audio_revision, plan_json, reason "
            "FROM chapter_output_revisions WHERE chapter_id=?",
            (chapter.id,),
        ).fetchone()
    assert archived == (
        2,
        1,
        1,
        '{"revision":1}',
        "regenerate-script:test",
    )


async def test_hybrid_search_combines_fts_and_sqlite_vec(tmp_path: Path) -> None:
    database = ProjectDatabase(tmp_path / "hybrid.sqlite3", "project-hybrid")
    chapters = split_chapters(
        "第1章\n\n雨夜里，李明藏起一封蓝色的信。\n\n第2章\n\n清晨的车站空无一人。",
        project_id="project-hybrid",
        source_label="book.txt",
        fallback_title="混合检索",
    )
    database.insert_chapters(chapters)
    refs = [ref for chapter in chapters for ref in chapter.source_refs]
    provider = FakeEmbeddingProvider()
    vectors = await provider.generate(request_id="index", texts=[ref.text for ref in refs])
    database.store_embeddings(refs, vectors)
    query = "蓝色的信"
    query_vector = (await provider.generate(request_id="query", texts=[query]))[0]
    results = database.search_hybrid(query, query_vector, limit=3)
    assert results
    assert any("蓝色" in result["text"] for result in results)


async def test_agent_grep_receipt_is_bounded_to_prior_chapters(tmp_path: Path) -> None:
    database = ProjectDatabase(tmp_path / "retrieval.sqlite3", "project-retrieval")
    chapters = split_chapters(
        "第1章\n\n李明把蓝色的信交给守门人。\n\n"
        "第2章\n\n守门人称李明为夜行者。\n\n"
        "第3章\n\n李明发现蓝色的信已经被拆开。",
        project_id="project-retrieval",
        source_label="book.txt",
        fallback_title="证据检索",
    )
    database.insert_chapters(chapters)
    embedding = FakeEmbeddingProvider()
    refs = [ref for chapter in chapters for ref in chapter.source_refs]
    database.store_embeddings(
        refs, await embedding.generate(request_id="index", texts=[ref.text for ref in refs])
    )

    async def embed_query(text: str) -> list[float]:
        return (await embedding.generate(request_id="query", texts=[text]))[0]

    receipt = await AgentEvidenceRetriever(database).retrieve(
        chapter=chapters[2],
        characters=[CharacterCard(id="character-li", name="李明", aliases=["夜行者"])],
        story_state={"facts": [], "open_threads": []},
        llm=FakeLlmProvider(),
        embed_query=embed_query,
        request_id="retrieval-test",
    )

    assert receipt.plan.probes
    assert receipt.selected
    assert all(hit.chapter_ordinal < 3 for hit in receipt.selected)
    assert any("李明" in hit.excerpt or "夜行者" in hit.excerpt for hit in receipt.selected)
    assert receipt.rounds <= receipt.limits["max_rounds"]


def test_character_card_changes_commit_atomically_with_revision_guard(tmp_path: Path) -> None:
    database = ProjectDatabase(tmp_path / "character-changes.sqlite3", "project-changes")
    chapter = split_chapters(
        "第1章\n\n露西向伊芙报上姓名。",
        project_id="project-changes",
        source_label="book.txt",
        fallback_title="角色变更",
    )[0]
    database.insert_chapters([chapter])
    existing = CharacterCard(id="character-eve", name="伊芙", revision=2)
    database.upsert_character(existing)
    updated = existing.model_copy(update={"aliases": ["伊芙·哈维因"], "revision": 3})
    added = CharacterCard(id="character-lucy", name="露西", revision=1)
    delta = MemoryDelta(
        chapter_id=chapter.id,
        character_card_changes=[
            CharacterCardChange(
                action="update",
                character_id=existing.id,
                base_revision=2,
                proposed_card=updated,
                evidence_refs=[chapter.source_refs[0].id],
            ),
            CharacterCardChange(
                action="add",
                character_id=added.id,
                proposed_card=added,
                evidence_refs=[chapter.source_refs[0].id],
            ),
        ],
    )

    database.commit_memory(chapter.id, delta, "批准角色档案")

    assert database.get_character(existing.id).aliases == ["伊芙·哈维因"]
    assert database.get_character(added.id).name == "露西"

    database.upsert_character(
        database.get_character(existing.id).model_copy(
            update={"description": "人工修改", "revision": 4}
        )
    )
    with pytest.raises(ValueError, match="changed after review"):
        database.commit_memory(chapter.id, delta, "过期批准")
