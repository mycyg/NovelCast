from __future__ import annotations

import asyncio
import hashlib
import json
import math
import shutil
import struct
import wave
from pathlib import Path
from typing import Any

from ..audio import acoustic_fingerprint
from ..schemas import ProviderKind
from .base import (
    AsrProvider,
    AudioEnhancementProvider,
    EmbeddingProvider,
    LlmProvider,
    MusicProvider,
    ProviderCapabilities,
    ProviderHealth,
    SfxProvider,
    TtsProvider,
)


class _FakeBase:
    id = "fake"
    provider_kind = ProviderKind.LLM

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            healthy=True, message="Deterministic test provider", version="fake-v1"
        )

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            kind=self.provider_kind,
            languages=["zh-CN", "en-US"],
            features=["deterministic", "offline"],
            local=True,
            supports_seed=True,
        )

    async def cancel(self, request_id: str) -> bool:
        return True

    async def version_report(self) -> dict[str, Any]:
        return {"id": self.id, "adapter": "fake", "revision": "fake-v1"}


class FakeLlmProvider(_FakeBase, LlmProvider):
    id = "fake-llm"
    provider_kind = ProviderKind.LLM

    async def generate(
        self,
        *,
        request_id: str,
        system: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
        seed: int | None = None,
    ) -> str:
        await asyncio.sleep(0)
        # Fake generation is deliberately small; the pipeline supplies a complete
        # deterministic fallback object in the prompt for contract tests.
        marker = "__NOVELCAST_FAKE_JSON__"
        if marker in prompt:
            return prompt.split(marker, 1)[1].strip()
        return json.dumps({"message": "ok"}, ensure_ascii=False)


class FakeEmbeddingProvider(_FakeBase, EmbeddingProvider):
    id = "fake-embedding"
    provider_kind = ProviderKind.EMBEDDING

    async def generate(self, *, request_id: str, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.shake_256(text.encode()).digest(1024)
            vector = [((byte / 255.0) * 2) - 1 for byte in digest]
            norm = math.sqrt(sum(value * value for value in vector)) or 1
            vectors.append([value / norm for value in vector])
        return vectors


def write_tone(
    path: Path,
    *,
    duration_seconds: float,
    frequency: float,
    volume: float = 0.12,
    sample_rate: int = 48_000,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(duration_seconds * sample_rate))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        for index in range(frames):
            attack = min(1.0, index / max(1, sample_rate * 0.02))
            release = min(1.0, (frames - index) / max(1, sample_rate * 0.04))
            envelope = min(attack, release)
            value = int(
                32767 * volume * envelope * math.sin(2 * math.pi * frequency * index / sample_rate)
            )
            output.writeframesraw(struct.pack("<h", value))
    return path


class FakeTtsProvider(_FakeBase, TtsProvider):
    id = "fake-tts"
    provider_kind = ProviderKind.TTS

    async def generate(
        self,
        *,
        request_id: str,
        text: str,
        output_path: Path,
        voice: dict[str, Any],
        performance: str,
        language: str,
        seed: int,
        expected_duration_ms: int | None = None,
        max_audio_ms: int | None = None,
        attempt: int = 1,
    ) -> Path:
        await asyncio.sleep(0)
        voice_key = str(voice.get("id", voice.get("preset_name", "narrator")))
        frequency = 160 + (int(hashlib.sha256(voice_key.encode()).hexdigest()[:4], 16) % 180)
        duration = max(0.65, min(30, len(text) * (0.2 if language.startswith("zh") else 0.065)))
        return write_tone(output_path, duration_seconds=duration, frequency=frequency, volume=0.14)


class FakeMusicProvider(_FakeBase, MusicProvider):
    id = "fake-music"
    provider_kind = ProviderKind.MUSIC

    async def generate(
        self,
        *,
        request_id: str,
        prompt: str,
        output_path: Path,
        duration_seconds: float,
        seed: int,
        lyrics: str = "[Intro]\n(instrumental)",
        negative_prompt: str | None = None,
    ) -> Path:
        await asyncio.sleep(0)
        return write_tone(
            output_path,
            duration_seconds=duration_seconds,
            frequency=82 + seed % 35,
            volume=0.055,
        )


class FakeSfxProvider(_FakeBase, SfxProvider):
    id = "fake-sfx"
    provider_kind = ProviderKind.SFX

    async def generate(
        self,
        *,
        request_id: str,
        prompt: str,
        output_path: Path,
        duration_seconds: float,
        seed: int,
    ) -> Path:
        await asyncio.sleep(0)
        return write_tone(
            output_path,
            duration_seconds=duration_seconds,
            frequency=460 + seed % 300,
            volume=0.08,
        )


class FakeAsrProvider(_FakeBase, AsrProvider):
    id = "fake-asr"
    provider_kind = ProviderKind.ASR

    async def generate(self, *, request_id: str, audio_path: Path, language: str) -> dict[str, Any]:
        await asyncio.sleep(0)
        sidecar = audio_path.with_suffix(".txt")
        return {
            "text": sidecar.read_text("utf-8") if sidecar.exists() else "",
            "language": language,
            "segments": [],
        }

    async def speaker_embedding(self, *, request_id: str, audio_path: Path) -> list[float] | None:
        await asyncio.sleep(0)
        return acoustic_fingerprint(audio_path)


class FakeAudioEnhancementProvider(_FakeBase, AudioEnhancementProvider):
    id = "fake-enhancement"
    provider_kind = ProviderKind.ENHANCEMENT

    async def generate(
        self,
        *,
        request_id: str,
        audio_path: Path,
        output_path: Path,
    ) -> Path:
        await asyncio.sleep(0)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(audio_path, output_path)
        sidecar = audio_path.with_suffix(".txt")
        if sidecar.is_file():
            shutil.copy2(sidecar, output_path.with_suffix(".txt"))
        return output_path
