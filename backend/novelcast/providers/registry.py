from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, TypeVar

from ..schemas import ProviderConfig, ProviderKind
from .base import BaseProvider
from .fake import (
    FakeAsrProvider,
    FakeAudioEnhancementProvider,
    FakeEmbeddingProvider,
    FakeLlmProvider,
    FakeMusicProvider,
    FakeSfxProvider,
    FakeTtsProvider,
)
from .remote import LocalAudioHttpProvider, OpenAICompatibleEmbedding, OpenAICompatibleLlm

ProviderT = TypeVar("ProviderT", bound=BaseProvider)


class ProviderRegistry:
    """Resolves providers and serializes unified-memory-heavy local work."""

    def __init__(self, *, allow_fake: bool = False) -> None:
        self._providers: dict[str, BaseProvider] = {}
        self._secrets: dict[str, str] = {}
        self._gpu_gate = asyncio.Semaphore(1)
        self.allow_fake = allow_fake
        for provider in (
            FakeLlmProvider(),
            FakeEmbeddingProvider(),
            FakeTtsProvider(),
            FakeMusicProvider(),
            FakeSfxProvider(),
            FakeAsrProvider(),
            FakeAudioEnhancementProvider(),
        ):
            self.register(provider)

    def register(self, provider: BaseProvider) -> None:
        self._providers[provider.id] = provider

    def set_secret(self, secret_ref: str, value: str) -> None:
        if not value:
            self._secrets.pop(secret_ref, None)
        else:
            self._secrets[secret_ref] = value

    def get_secret(self, secret_ref: str) -> str | None:
        return self._secrets.get(secret_ref)

    def configure(self, configs: list[ProviderConfig]) -> None:
        for config in configs:
            if not config.enabled:
                continue
            if config.adapter == "openai-compatible":
                secret = self._secrets.get(config.secret_ref or "", "")
                if config.secret_ref and not secret:
                    self._providers.pop(config.id, None)
                    continue
                self.register(
                    OpenAICompatibleLlm(
                        config.id,
                        config.base_url or "http://127.0.0.1:8000/v1",
                        config.model,
                        secret,
                        config.options,
                    )
                )
            elif config.adapter == "openai-compatible-embedding":
                secret = self._secrets.get(config.secret_ref or "", "")
                self.register(
                    OpenAICompatibleEmbedding(
                        config.id,
                        config.base_url or "http://127.0.0.1:17830/v1",
                        config.model,
                        secret,
                    )
                )
            elif config.adapter == "local-audio-http":
                self.register(
                    LocalAudioHttpProvider(
                        config.id,
                        config.kind,
                        config.base_url or "http://127.0.0.1:8001",
                        config.model,
                        str(config.options.get("revision", "unpinned")),
                        config.options,
                    )
                )

    def get(self, provider_id: str) -> BaseProvider:
        try:
            return self._providers[provider_id]
        except KeyError as error:
            raise KeyError(f"Provider is not configured: {provider_id}") from error

    def resolve(self, kind: ProviderKind, configs: list[ProviderConfig]) -> BaseProvider:
        for config in configs:
            if config.enabled and config.kind == kind:
                provider = self._providers.get(config.id)
                if provider is not None:
                    return provider
        if self.allow_fake:
            return self.get(f"fake-{kind.value}")
        raise KeyError(
            f"No enabled {kind.value} provider is configured. "
            "Install/select a model or enable test providers."
        )

    async def resolve_healthy(
        self, kind: ProviderKind, configs: list[ProviderConfig]
    ) -> BaseProvider:
        messages: list[str] = []
        for config in configs:
            if not config.enabled or config.kind != kind:
                continue
            provider = self._providers.get(config.id)
            if provider is None:
                continue
            health = await provider.health_check()
            if health.healthy:
                return provider
            messages.append(f"{config.id}: {health.message}")
        if self.allow_fake:
            return self.get(f"fake-{kind.value}")
        detail = "; ".join(messages) or "no provider is configured"
        raise RuntimeError(f"No healthy provider for {kind.value}: {detail}")

    def list(self) -> list[BaseProvider]:
        return list(self._providers.values())

    @asynccontextmanager
    async def heavy_slot(self) -> AsyncIterator[None]:
        async with self._gpu_gate:
            yield

    async def report(self) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for provider in self.list():
            health = await provider.health_check()
            reports.append(
                {
                    "id": provider.id,
                    "capabilities": provider.capabilities().model_dump(mode="json"),
                    "health": health.model_dump(mode="json"),
                    "version": await provider.version_report(),
                }
            )
        return reports
