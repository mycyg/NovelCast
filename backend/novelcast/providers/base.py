from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..schemas import ProviderKind


class ProviderCapabilities(BaseModel):
    kind: ProviderKind
    languages: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    max_input_tokens: int | None = None
    local: bool = True
    supports_seed: bool = False
    supports_cancel: bool = True
    supports_progress: bool = False
    supports_negative_prompt: bool = False
    max_duration_seconds: float | None = None


class ProviderHealth(BaseModel):
    healthy: bool
    message: str = ""
    version: str = "unknown"


class BaseProvider(ABC):
    id: str

    @abstractmethod
    async def health_check(self) -> ProviderHealth: ...

    @abstractmethod
    def capabilities(self) -> ProviderCapabilities: ...

    @abstractmethod
    async def cancel(self, request_id: str) -> bool: ...

    @abstractmethod
    async def version_report(self) -> dict[str, Any]: ...


class LlmProvider(BaseProvider, ABC):
    @abstractmethod
    async def generate(
        self,
        *,
        request_id: str,
        system: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
        seed: int | None = None,
    ) -> str: ...


class EmbeddingProvider(BaseProvider, ABC):
    @abstractmethod
    async def generate(self, *, request_id: str, texts: list[str]) -> list[list[float]]: ...


class TtsProvider(BaseProvider, ABC):
    @abstractmethod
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
    ) -> Path: ...


class MusicProvider(BaseProvider, ABC):
    @abstractmethod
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
    ) -> Path: ...


class SfxProvider(BaseProvider, ABC):
    @abstractmethod
    async def generate(
        self,
        *,
        request_id: str,
        prompt: str,
        output_path: Path,
        duration_seconds: float,
        seed: int,
    ) -> Path: ...


class AsrProvider(BaseProvider, ABC):
    @abstractmethod
    async def generate(
        self, *, request_id: str, audio_path: Path, language: str
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def speaker_embedding(
        self, *, request_id: str, audio_path: Path
    ) -> list[float] | None: ...


class AudioEnhancementProvider(BaseProvider, ABC):
    @abstractmethod
    async def generate(
        self,
        *,
        request_id: str,
        audio_path: Path,
        output_path: Path,
    ) -> Path: ...
