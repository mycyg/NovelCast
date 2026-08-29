from __future__ import annotations

from pathlib import Path

import pytest
from novelcast.audio import (
    MusicTakeSource,
    assemble_music_takes,
    file_sha256,
    inspect_wav,
    wav_duration_ms,
)
from novelcast.pipeline import (
    ProductionPipeline,
    _manual_music_asset,
    _manual_music_review_path,
    _read_score_checkpoint,
    _score_checkpoint_asset,
    _score_checkpoint_signature,
    _write_score_checkpoint,
    content_hash,
)
from novelcast.providers import ProviderRegistry
from novelcast.providers.fake import (
    FakeAsrProvider,
    FakeMusicProvider,
    FakeTtsProvider,
    write_tone,
)
from novelcast.schemas import Chapter, ChapterScorePlan, ScoreReel


class ScriptedAsrProvider(FakeAsrProvider):
    def __init__(self, provider_id: str, text: str) -> None:
        self.id = provider_id
        self.text = text
        self.calls = 0

    async def generate(self, **_: object) -> dict[str, str]:
        self.calls += 1
        return {"text": self.text}


class FailingMusicProvider(FakeMusicProvider):
    id = "failing-music"

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, **_: object) -> Path:
        self.calls += 1
        raise TimeoutError("primary music timed out")


class ShortMusicProvider(FakeMusicProvider):
    id = "short-music"

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, **kwargs: object) -> Path:
        self.calls += 1
        return write_tone(
            Path(kwargs["output_path"]), duration_seconds=0.4, frequency=90 + self.calls
        )


@pytest.mark.asyncio
async def test_fake_provider_contracts(tmp_path: Path) -> None:
    tts = FakeTtsProvider()
    assert (await tts.health_check()).healthy
    speech = await tts.generate(
        request_id="speech",
        text="你好，广播剧。",
        output_path=tmp_path / "speech.wav",
        voice={"id": "hero"},
        performance="neutral",
        language="zh-CN",
        seed=4,
    )
    assert speech.exists()
    assert not inspect_wav(speech)["silent"]

    music = FakeMusicProvider()
    score = await music.generate(
        request_id="music",
        prompt="instrumental, no vocals",
        output_path=tmp_path / "music.wav",
        duration_seconds=1,
        seed=8,
    )
    assert score.exists()

    speech.with_suffix(".txt").write_text("你好，广播剧。", "utf-8")
    transcription = await FakeAsrProvider().generate(
        request_id="asr", audio_path=speech, language="zh-CN"
    )
    assert transcription["text"] == "你好，广播剧。"
    assert await tts.cancel("not-running")


@pytest.mark.asyncio
async def test_music_vocals_require_secondary_asr_confirmation(tmp_path: Path) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    primary = ScriptedAsrProvider("whisper", "Thank you.")
    confirmation = ScriptedAsrProvider("qwen3-asr", "")

    detected = await pipeline._music_has_confirmed_vocals(
        primary=primary,
        confirmation=confirmation,
        request_id="music-check",
        path=tmp_path / "instrumental.wav",
        language="zh-CN",
    )

    assert not detected
    assert primary.calls == 1
    assert confirmation.calls == 1

    confirmation.text = "有人正在唱歌"
    assert await pipeline._music_has_confirmed_vocals(
        primary=primary,
        confirmation=confirmation,
        request_id="music-check-confirmed",
        path=tmp_path / "vocals.wav",
        language="zh-CN",
    )


@pytest.mark.asyncio
async def test_music_vocals_skip_confirmation_when_primary_is_empty(tmp_path: Path) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    primary = ScriptedAsrProvider("whisper", "")
    confirmation = ScriptedAsrProvider("qwen3-asr", "不应调用")

    detected = await pipeline._music_has_confirmed_vocals(
        primary=primary,
        confirmation=confirmation,
        request_id="music-check-empty",
        path=tmp_path / "instrumental.wav",
        language="zh-CN",
    )

    assert not detected
    assert confirmation.calls == 0


@pytest.mark.asyncio
async def test_music_generation_error_retries_music3_then_preserves_checkpoint(
    tmp_path: Path,
) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    events: list[str] = []
    music = FailingMusicProvider()

    with pytest.raises(RuntimeError, match="断点"):
        await pipeline._music_asset(
            provider=music,
            asr=ScriptedAsrProvider("qwen3-asr", ""),
            confirmation_asr=None,
            cache_dir=tmp_path,
            request_id="music-error",
            prompt="restrained instrumental underscore",
            negative_prompt="singing, lyrics, humming",
            lyrics="[instrumental]",
            duration_ms=1_000,
            seed=41,
            language="zh-CN",
            progress=lambda message, *_: events.append(message),
            progress_value=0.72,
            current=1,
            total=1,
            cancelled=lambda: False,
        )

    assert music.calls == 2
    assert any("正在原模型重试" in message for message in events)
    assert all("备用模型" not in message for message in events)


@pytest.mark.asyncio
async def test_short_music_output_is_kept_as_a_usable_take(
    tmp_path: Path,
) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    music = ShortMusicProvider()
    events: list[str] = []

    asset, seed = await pipeline._music_asset(
        provider=music,
        asr=ScriptedAsrProvider("qwen3-asr", ""),
        confirmation_asr=None,
        cache_dir=tmp_path,
        request_id="short-music",
        prompt="instrumental",
        negative_prompt="vocals",
        lyrics="[instrumental]",
        duration_ms=1_000,
        seed=50,
        language="zh-CN",
        progress=lambda message, *_: events.append(message),
        progress_value=0.72,
        current=1,
        total=1,
        cancelled=lambda: False,
    )

    assert asset.is_file()
    assert seed == 50
    assert music.calls == 1
    assert not list((tmp_path / "quarantine" / "music").glob("*.wav"))
    assert any("将由编排器续接" in message for message in events)


def test_music_assembler_combines_short_takes_to_exact_duration(tmp_path: Path) -> None:
    takes: list[MusicTakeSource] = []
    for index, frequency in enumerate((82, 98, 110), start=1):
        path = write_tone(
            tmp_path / f"take-{index}.wav", duration_seconds=5.2, frequency=frequency
        )
        takes.append(
            MusicTakeSource(
                take_id=f"take-{index}",
                path=path,
                seed=index,
                role="primary" if index == 1 else "continuation",
            )
        )

    output = tmp_path / "assembled.wav"
    segments = assemble_music_takes(
        takes, output, 11_865, preferred_crossfade_ms=1_300
    )

    assert abs(wav_duration_ms(output) - 11_865) <= 2
    assert [segment.take_id for segment in segments] == ["take-1", "take-2", "take-3"]
    assert all(not segment.reused for segment in segments)
    assert segments[-1].timeline_end_ms == 11_865


def test_music_assembler_fits_near_length_take_without_regeneration(tmp_path: Path) -> None:
    path = write_tone(tmp_path / "approved.wav", duration_seconds=12, frequency=82)
    output = tmp_path / "fitted.wav"

    segments = assemble_music_takes(
        [MusicTakeSource(take_id="approved", path=path, seed=30_000)],
        output,
        11_865,
    )

    assert abs(wav_duration_ms(output) - 11_865) <= 2
    assert len(segments) == 1
    assert 0.97 <= segments[0].tempo_ratio <= 1.03


@pytest.mark.asyncio
async def test_music_vocal_qa_keeps_music3_after_both_candidates_are_flagged(
    tmp_path: Path,
) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))
    events: list[str] = []
    vocals = ScriptedAsrProvider("qwen3-asr-primary", "有人正在哼唱")
    confirmation = ScriptedAsrProvider("qwen3-asr-confirmation", "有人正在哼唱")

    asset, seed = await pipeline._music_asset(
        provider=FakeMusicProvider(),
        asr=vocals,
        confirmation_asr=confirmation,
        cache_dir=tmp_path,
        request_id="music-vocals",
        prompt="restrained instrumental underscore",
        negative_prompt="singing, lyrics, humming",
        lyrics="[instrumental]",
        duration_ms=1_000,
        seed=72,
        language="zh-CN",
        progress=lambda message, *_: events.append(message),
        progress_value=0.72,
        current=1,
        total=1,
        cancelled=lambda: False,
    )

    assert asset.is_file()
    assert seed == 73
    assert vocals.calls == 2
    assert confirmation.calls == 2
    assert any("已保留 Music3 素材" in message for message in events)


@pytest.mark.asyncio
async def test_single_asr_hallucination_does_not_reject_music(tmp_path: Path) -> None:
    pipeline = ProductionPipeline(ProviderRegistry(allow_fake=True))

    detected = await pipeline._music_has_confirmed_vocals(
        primary=ScriptedAsrProvider("qwen3-asr", "Thank you"),
        confirmation=None,
        request_id="single-asr",
        path=tmp_path / "instrumental.wav",
        language="zh-CN",
    )

    assert not detected


def test_score_checkpoint_restores_only_verified_completed_reel(tmp_path: Path) -> None:
    chapter = Chapter(id="chapter-3", ordinal=3, title="第三章", source_text="测试")
    reel = ScoreReel(
        id="score-reel-001",
        start_ms=0,
        end_ms=1_000,
        prompt="instrumental",
        negative_prompt="vocals",
        lyrics="[instrumental]",
        seed=30_000,
    )
    plan = ChapterScorePlan(
        chapter_id=chapter.id,
        duration_ms=1_000,
        theme_revision="theme-a",
        reels=[reel],
    )
    provider_version = {"id": "minimax-music3-mlx", "revision": "music3-test"}
    signature = _score_checkpoint_signature(chapter, plan, provider_version)
    checkpoint_path = tmp_path / "checkpoints" / "score.json"
    asset = tmp_path / "music" / "reel.wav"
    write_tone(asset, duration_seconds=1, frequency=82)
    payload = _read_score_checkpoint(checkpoint_path, signature)
    payload["completed"] = {
        reel.id: {
            "reel_hash": content_hash(reel.model_dump(mode="json")),
            "asset_path": str(asset.relative_to(tmp_path)),
            "sha256": file_sha256(asset),
            "duration_ms": 1_000,
            "seed": reel.seed,
        }
    }
    _write_score_checkpoint(checkpoint_path, payload)

    restored_payload = _read_score_checkpoint(checkpoint_path, signature)
    restored = _score_checkpoint_asset(
        cache_dir=tmp_path, checkpoint=restored_payload, reel=reel
    )

    assert restored == (asset.resolve(), reel.seed)
    asset.write_bytes(b"corrupt")
    assert _score_checkpoint_asset(
        cache_dir=tmp_path, checkpoint=restored_payload, reel=reel
    ) is None


def test_manual_music_review_restores_user_approved_asset(tmp_path: Path) -> None:
    chapter = Chapter(id="chapter-3", ordinal=3, title="第三章", source_text="")
    reel = ScoreReel(
        id="score-reel-001",
        start_ms=0,
        end_ms=1_000,
        scene_ids=["scene-1"],
        prompt="instrumental",
        negative_prompt="vocals",
        lyrics="[instrumental]",
        seed=30_000,
    )
    asset = tmp_path / "music" / "approved.wav"
    write_tone(asset, duration_seconds=1.2, frequency=82)
    review_path = _manual_music_review_path(tmp_path, chapter, reel)
    _write_score_checkpoint(
        review_path,
        {
            "approved": True,
            "asset_path": str(asset.relative_to(tmp_path)),
            "sha256": file_sha256(asset),
            "seed": reel.seed,
            "scene_ids": reel.scene_ids,
        },
    )

    assert _manual_music_asset(
        cache_dir=tmp_path, chapter=chapter, reel=reel
    ) == (asset.resolve(), reel.seed)
    narrowed_reel = reel.model_copy(update={"scene_ids": ["scene-1", "scene-3"]})
    assert _manual_music_asset(
        cache_dir=tmp_path, chapter=chapter, reel=narrowed_reel
    ) == (asset.resolve(), reel.seed)

    changed_reel = reel.model_copy(update={"scene_ids": ["scene-2"]})
    assert _manual_music_asset(
        cache_dir=tmp_path, chapter=chapter, reel=changed_reel
    ) is None
