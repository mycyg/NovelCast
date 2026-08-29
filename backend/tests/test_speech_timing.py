from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from novelcast.audio import (
    MusicTakeSource,
    analyze_speech_timing,
    estimate_voice_pitch_hz,
    inspect_wav,
    normalize_speech_clip,
)
from novelcast.pipeline import (
    ChapterSoundDirection,
    ProductionPipeline,
    ScoreSectionDirection,
    _coverage_report,
    _estimated_speech_duration_ms,
    _fallback_split_long_lines,
    _line_pause_ms,
    _score_plan,
    _score_take_generation_required,
    _speech_generation_issues,
    _stabilize_sound_direction,
    _transcript_boundaries_match,
    _voice_presentation_issue,
)
from novelcast.providers import ProviderRegistry
from novelcast.providers.fake import FakeAsrProvider, FakeTtsProvider, write_tone
from novelcast.schemas import (
    AdaptationMode,
    AudioCue,
    Chapter,
    ChapterPlan,
    CharacterIdentity,
    DialogueLine,
    Scene,
    ScoreReel,
)


def _speech_sample(path: Path, leading_ms: int, speech_ms: int = 10_000) -> Path:
    rate = 24_000
    silence = np.zeros(round(rate * leading_ms / 1_000), dtype=np.float32)
    time = np.arange(round(rate * speech_ms / 1_000), dtype=np.float32) / rate
    tone = 0.14 * np.sin(2 * np.pi * 220 * time)
    fade = min(len(tone) // 2, round(rate * 0.02))
    tone[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    tone[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    sf.write(path, np.concatenate([silence, tone]), rate, subtype="PCM_24")
    return path


def _timestamps(leading_ms: int, speech_ms: int = 10_000) -> dict[str, object]:
    return {
        "words": [
            {
                "word": "测试",
                "start": leading_ms / 1_000,
                "end": (leading_ms + speech_ms) / 1_000,
            }
        ]
    }


def test_voice_pitch_gate_rejects_obvious_girl_mismatch(tmp_path: Path) -> None:
    rate = 24_000
    time = np.arange(rate * 2, dtype=np.float32) / rate
    low = tmp_path / "low.wav"
    high = tmp_path / "high.wav"
    sf.write(low, 0.15 * np.sin(2 * np.pi * 110 * time), rate, subtype="PCM_24")
    sf.write(high, 0.15 * np.sin(2 * np.pi * 220 * time), rate, subtype="PCM_24")
    girl = CharacterIdentity(
        id="girl",
        name="少女身体",
        presentation="女性",
        voice_direction="年轻女性声线",
    )

    low_pitch = estimate_voice_pitch_hz(low)
    high_pitch = estimate_voice_pitch_hz(high)

    assert low_pitch == pytest.approx(110, abs=4)
    assert high_pitch == pytest.approx(220, abs=4)
    assert _voice_presentation_issue(girl, low_pitch)
    assert _voice_presentation_issue(girl, high_pitch) is None


def test_normalizes_immediate_and_variable_speech_onsets(tmp_path: Path) -> None:
    for leading_ms in (0, 300, 1_000, 3_000):
        source = _speech_sample(tmp_path / f"raw-{leading_ms}.wav", leading_ms)
        timing = analyze_speech_timing(source, _timestamps(leading_ms))
        output = tmp_path / f"normalized-{leading_ms}.wav"

        result = normalize_speech_clip(source, output, timing)
        measured = analyze_speech_timing(output)

        assert result.first_word_offset_ms == 160
        assert 130 <= measured.acoustic_onset_ms <= 190
        assert result.last_word_offset_ms - result.first_word_offset_ms == 10_000
        assert result.duration_ms in range(10_260, 10_301)
        assert not inspect_wav(output)["silent"]


def test_preserves_expressive_preroll_and_rejects_extreme_leading_silence(
    tmp_path: Path,
) -> None:
    expressive = _speech_sample(tmp_path / "expressive.wav", 1_000)
    expressive_timing = analyze_speech_timing(expressive, _timestamps(1_000))
    normalized = normalize_speech_clip(
        expressive,
        tmp_path / "expressive-normalized.wav",
        expressive_timing,
        performance="低语、迟疑",
    )
    assert normalized.first_word_offset_ms == 390

    for leading_ms in (6_000, 45_000):
        source = _speech_sample(tmp_path / f"invalid-{leading_ms}.wav", leading_ms)
        timing = analyze_speech_timing(source, _timestamps(leading_ms))
        issues = _speech_generation_issues(
            inspect_wav(source),
            timing,
            minimum_ms=5_000,
            maximum_ms=20_000,
        )
        assert any("前导空白" in issue for issue in issues)


def test_ignores_unreliable_out_of_order_whisper_word_timestamps(
    tmp_path: Path,
) -> None:
    source = _speech_sample(tmp_path / "timestamp-drift.wav", 420)
    transcript = {
        "segments": [
            {
                "start": 9.28,
                "end": 10.30,
                "words": [{"word": "整句", "start": 9.28, "end": 10.30}],
            },
            {"start": 2.94, "end": 5.84, "words": []},
            {"start": 5.84, "end": 8.36, "words": []},
        ]
    }

    timing = analyze_speech_timing(source, transcript)

    assert timing.acoustic_onset_ms == 420
    assert timing.first_word_ms == 420
    assert timing.last_word_ms >= 10_300
    assert timing.confidence < 0.9


def _line(
    line_id: str,
    speaker: str,
    *,
    kind: str = "dialogue",
    text: str = "台词",
) -> DialogueLine:
    return DialogueLine(
        id=line_id,
        kind=kind,
        speaker_id=speaker,
        speaker_name="旁白" if speaker == "narrator" else speaker,
        identity_id=f"{speaker}-default",
        identity_name="旁白" if speaker == "narrator" else speaker,
        text=text,
        source_refs=["source-1"],
        pause_after_ms=0,
    )


def test_timeline_gaps_depend_on_role_changes_not_wav_padding() -> None:
    first = _line("one", "hero")
    same = _line("two", "hero")
    other = _line("three", "friend")
    narrator = _line("four", "narrator", kind="narration")

    assert 250 <= _line_pause_ms(first, same, scene_changed=False) <= 450
    assert 550 <= _line_pause_ms(first, other, scene_changed=False) <= 750
    assert 750 <= _line_pause_ms(first, narrator, scene_changed=False) <= 950
    assert 1_200 <= _line_pause_ms(first, other, scene_changed=True) <= 1_800


def test_transcript_boundary_gate_detects_lost_first_or_last_word() -> None:
    assert _transcript_boundaries_match("伊芙醒来了", "伊芙已经醒来了")
    assert _transcript_boundaries_match("博文罗斯", "伯文罗斯")
    assert not _transcript_boundaries_match("伊芙醒来了", "芙醒来了")
    assert not _transcript_boundaries_match("伊芙醒来了", "伊芙醒来")


def test_score_plan_covers_the_entire_chapter_with_instrumental_reels() -> None:
    chapter = Chapter(id="chapter-1", ordinal=1, title="长夜", source_text="")
    scene = Scene(id="scene-1", title="长夜", dramatic_goal="从怀疑走向决断")
    voice = AudioCue(
        id="voice-1",
        scene_id=scene.id,
        kind="dialogue",
        prompt="出发。",
        start_ms=1_200,
        duration_ms=2_000,
    )

    plan = _score_plan(chapter, [scene], [voice], 250_000, provider_max_seconds=120)
    coverage = _coverage_report(
        [(reel.start_ms, reel.end_ms) for reel in plan.reels], plan.duration_ms
    )

    assert plan.reels[0].start_ms == 0
    assert plan.reels[-1].end_ms == plan.duration_ms
    assert coverage.passed
    assert coverage.coverage_ratio == 1
    assert coverage.max_gap_ms == 0
    assert all(reel.end_ms - reel.start_ms <= 120_000 for reel in plan.reels)
    assert all("humming" in reel.negative_prompt for reel in plan.reels)
    assert all("Vocal Details: None" in reel.prompt for reel in plan.reels)


def test_score_reel_boundary_prefers_scene_change_and_carries_dialogue_anchors() -> None:
    chapter = Chapter(id="chapter-3", ordinal=3, title="旅行", source_text="")
    first = Scene(
        id="scene-1",
        title="启程",
        location="马车旁",
        dramatic_goal="从谨慎到出发",
    )
    second = Scene(
        id="scene-2",
        title="语言之谜",
        location="马车内",
        dramatic_goal="从怀疑到敬畏",
    )
    cues = [
        AudioCue(
            id="voice-1",
            scene_id=first.id,
            kind="narration",
            prompt="马车已在堡外等候。",
            speaker_name="旁白",
            start_ms=1_200,
            duration_ms=3_000,
        ),
        AudioCue(
            id="voice-2",
            scene_id=first.id,
            kind="dialogue",
            prompt="我们现在出发。",
            speaker_name="伊芙",
            start_ms=111_000,
            duration_ms=3_000,
        ),
        AudioCue(
            id="voice-3",
            scene_id=second.id,
            kind="dialogue",
            prompt="你能听懂这种语言？",
            speaker_name="博文罗斯",
            start_ms=118_000,
            duration_ms=3_000,
        ),
    ]

    plan = _score_plan(
        chapter,
        [first, second],
        cues,
        210_000,
        provider_max_seconds=120,
    )

    assert plan.reels[0].end_ms == 116_000
    assert plan.reels[1].start_ms == 106_000
    assert "dialogue anchor" in plan.reels[0].prompt
    assert "启程" in plan.reels[0].prompt
    assert "语言之谜" in plan.reels[1].prompt


def test_llm_score_edit_sheet_is_snapped_split_and_keeps_full_coverage() -> None:
    chapter = Chapter(id="chapter-4", ordinal=4, title="漫长追逐", source_text="")
    lines = [_line(f"line-{index:02d}", "hero") for index in range(11)]
    scene = Scene(
        id="scene-1",
        title="追逐",
        location="长廊",
        dramatic_goal="克制地累积紧张感",
        lines=lines,
    )
    plan = ChapterPlan(
        chapter_id=chapter.id,
        title=chapter.title,
        strategy=AdaptationMode.FAITHFUL,
        target_minutes=5,
        synopsis="追逐持续升级",
        scenes=[scene],
    )
    cues = [
        AudioCue(
            id=f"cue-{line.id}",
            line_id=line.id,
            scene_id=scene.id,
            kind="dialogue",
            prompt=line.text,
            start_ms=1_000 + index * 25_000,
            duration_ms=4_000,
            first_word_offset_ms=160,
            last_word_offset_ms=3_800,
        )
        for index, line in enumerate(lines)
    ]
    candidate = ChapterSoundDirection(
        chapter_id=chapter.id,
        score_sections=[
            ScoreSectionDirection(
                id="opening",
                start_line_id=lines[0].id,
                theme_id="pursuit",
                material_strategy="new",
                take_target_seconds=38,
                purpose="establish",
                music_direction="低音弦乐与微弱脉冲逐步推进",
            )
        ],
    )

    stabilized = _stabilize_sound_direction(candidate, plan, cues, 260_000)
    score = _score_plan(
        chapter,
        [scene],
        cues,
        260_000,
        sound_direction=stabilized,
    )
    coverage = _coverage_report(
        [(reel.start_ms, reel.end_ms) for reel in score.reels], score.duration_ms
    )

    assert len(stabilized.score_sections) >= 4
    assert all(
        later.start_ms - earlier.start_ms <= 83_000
        for earlier, later in zip(score.reels, score.reels[1:], strict=False)
    )
    assert all(reel.end_ms - reel.start_ms <= 83_000 for reel in score.reels)
    assert all(25_000 <= reel.take_target_ms <= 60_000 for reel in score.reels)
    assert score.reels[0].material_strategy == "new"
    assert all(
        reel.material_strategy == "continue" for reel in score.reels[1:]
    )
    assert coverage.passed
    assert coverage.max_gap_ms == 0
    assert "line line-00" in score.reels[0].prompt


def test_reuse_and_continue_do_not_request_a_new_music_take(tmp_path: Path) -> None:
    source = MusicTakeSource(
        take_id="theme-take",
        path=tmp_path / "theme.wav",
        seed=1,
    )
    common = {
        "id": "score-reel-002",
        "start_ms": 20_000,
        "end_ms": 60_000,
        "theme_id": "main",
        "prompt": "instrumental",
        "negative_prompt": "vocals",
        "lyrics": "[instrumental]",
    }

    for strategy in ("reuse", "continue"):
        reel = ScoreReel(**common, material_strategy=strategy)
        assert not _score_take_generation_required(reel, [], [source])
    variation = ScoreReel(**common, material_strategy="variation")
    assert _score_take_generation_required(variation, [], [source])


def test_fake_semantic_split_preserves_attribution_and_hard_duration_limit() -> None:
    line = _line("long", "hero", text="这是一个需要被拆开的完整句子。" * 40)
    scene = Scene(id="scene-1", title="场景", lines=[line], source_refs=["source-1"])
    plan = ChapterPlan(
        chapter_id="chapter-1",
        title="章节",
        strategy=AdaptationMode.FAITHFUL,
        target_minutes=5,
        synopsis="测试",
        scenes=[scene],
    )

    split = _fallback_split_long_lines(plan, "zh-CN")
    parts = split.scenes[0].lines

    assert len(parts) > 1
    assert all(part.speaker_id == line.speaker_id for part in parts)
    assert all(part.identity_id == line.identity_id for part in parts)
    assert all(part.source_refs == line.source_refs for part in parts)
    assert all(_estimated_speech_duration_ms(part.text, "zh-CN") <= 30_000 for part in parts)


class _AlwaysMismatchAsr(FakeAsrProvider):
    async def generate(self, **_: Any) -> dict[str, object]:
        return {"text": "完全不同的内容", "segments": []}


@pytest.mark.asyncio
async def test_repeated_asr_mismatch_keeps_best_candidate_for_listen_review(
    tmp_path: Path,
) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    phases: list[str] = []
    line = _line("fallback", "hero", text="博文罗斯？")

    qa = await pipeline._prepare_speech_line(
        tts=FakeTtsProvider(),
        asr=_AlwaysMismatchAsr(),
        enhancer=None,
        line=line,
        index=0,
        total_lines=1,
        voice={"id": "hero", "seed": 7},
        provider_version={"revision": "fake-v1"},
        language="zh-CN",
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        normalized_dir=tmp_path / "normalized",
        cache_dir=tmp_path / "cache",
        reference_vector=None,
        job_id="fallback-job",
        progress=lambda _stage, _value, details: phases.append(details["phase"]),
        cancelled=lambda: False,
    )

    assert qa["requires_listen"] is True
    assert qa["generation"]["qa_override"] is True
    assert qa["qa_warning"]
    assert "speech_qa_fallback" in phases
    assert qa["path"].is_file()
    assert not qa["silent"]


class _AlwaysTooShortTts(FakeTtsProvider):
    async def generate(self, **kwargs: Any) -> Path:
        return write_tone(
            kwargs["output_path"],
            duration_seconds=0.12,
            frequency=240,
            volume=0.14,
        )


@pytest.mark.asyncio
async def test_repeated_duration_gate_failure_keeps_playable_candidate(
    tmp_path: Path,
) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    phases: list[str] = []
    line = _line("short-fallback", "hero", text="您说。")

    qa = await pipeline._prepare_speech_line(
        tts=_AlwaysTooShortTts(),
        asr=FakeAsrProvider(),
        enhancer=None,
        line=line,
        index=0,
        total_lines=1,
        voice={"id": "hero", "seed": 7},
        provider_version={"revision": "fake-v1"},
        language="zh-CN",
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        normalized_dir=tmp_path / "normalized",
        cache_dir=tmp_path / "cache",
        reference_vector=None,
        job_id="short-fallback-job",
        progress=lambda _stage, _value, details: phases.append(details["phase"]),
        cancelled=lambda: False,
    )

    assert qa["requires_listen"] is True
    assert qa["generation"]["qa_override"] is True
    assert "有效语音明显过短" in qa["qa_warning"]
    assert "speech_qa_fallback" in phases
    assert qa["path"].is_file()
    assert not qa["silent"]
