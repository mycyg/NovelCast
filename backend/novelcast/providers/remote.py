from __future__ import annotations

import asyncio
import json
import math
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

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


class OpenAICompatibleEmbedding(EmbeddingProvider):
    def __init__(self, provider_id: str, base_url: str, model: str, api_key: str = ""):
        self.id = provider_id
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self._active: dict[str, asyncio.Task[Any]] = {}

    async def health_check(self) -> ProviderHealth:
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/models", headers=headers)
            return ProviderHealth(
                healthy=response.is_success,
                message=f"HTTP {response.status_code}",
                version=self.model,
            )
        except httpx.HTTPError as error:
            return ProviderHealth(healthy=False, message=str(error), version=self.model)

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            kind=ProviderKind.EMBEDDING,
            languages=["*"],
            features=["batch", "1024-dim"],
            local=self.base_url.startswith(("http://127.0.0.1", "http://localhost")),
        )

    async def generate(self, *, request_id: str, texts: list[str]) -> list[list[float]]:
        async def call() -> list[list[float]]:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            async with httpx.AsyncClient(timeout=httpx.Timeout(240)) as client:
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": texts},
                )
                response.raise_for_status()
                rows = sorted(response.json()["data"], key=lambda item: item["index"])
                return [row["embedding"] for row in rows]

        task = asyncio.create_task(call())
        self._active[request_id] = task
        try:
            return await task
        finally:
            self._active.pop(request_id, None)

    async def cancel(self, request_id: str) -> bool:
        task = self._active.get(request_id)
        if task is None:
            return False
        task.cancel()
        return True

    async def version_report(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "adapter": "openai-compatible-embedding",
            "model": self.model,
            "base_url": self.base_url,
        }


class OpenAICompatibleLlm(LlmProvider):
    def __init__(
        self,
        provider_id: str,
        base_url: str,
        model: str,
        api_key: str,
        options: dict[str, Any] | None = None,
    ):
        self.id = provider_id
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.options = options or {}
        self._active: dict[str, asyncio.Task[Any]] = {}

    async def health_check(self) -> ProviderHealth:
        local = self.base_url.startswith(("http://127.0.0.1", "http://localhost"))
        if not self.api_key and not local:
            return ProviderHealth(healthy=False, message="Keychain credential is not loaded")
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(
                    f"{self.base_url}/models",
                    headers=headers,
                )
            return ProviderHealth(
                healthy=response.is_success,
                message=f"HTTP {response.status_code}",
                version=self.model,
            )
        except httpx.HTTPError as error:
            return ProviderHealth(healthy=False, message=str(error), version=self.model)

    def capabilities(self) -> ProviderCapabilities:
        is_deepseek = "api.deepseek.com" in self.base_url
        return ProviderCapabilities(
            kind=ProviderKind.LLM,
            languages=["*"],
            features=["json", "tool-calling", "structured-output"],
            max_input_tokens=int(self.options.get("max_input_tokens", 1_000_000)),
            local=self.base_url.startswith(("http://127.0.0.1", "http://localhost")),
            supports_seed=not is_deepseek,
        )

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
        is_deepseek = "api.deepseek.com" in self.base_url
        payload: dict[str, Any] = {
            # This alias refers to the exact snapshot path supplied when the
            # managed MLX worker starts, avoiding a second remote resolution.
            "model": "default_model" if self.options.get("managed_worker") else self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "max_tokens": int(self.options.get("max_output_tokens", 32_000)),
        }
        if is_deepseek:
            payload["thinking"] = {"type": str(self.options.get("thinking", "disabled"))}
        if seed is not None and not is_deepseek:
            payload["seed"] = seed
        if json_schema:
            if is_deepseek:
                payload["messages"][0]["content"] += (
                    " 必须返回且只返回一个符合指定结构的 JSON 对象。"
                )
                payload["messages"][-1]["content"] += (
                    "\n\n输出必须满足以下 JSON Schema；不要使用 Markdown 代码块：\n"
                    + json.dumps(json_schema, ensure_ascii=False)
                )
            else:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "novelcast_output", "schema": json_schema},
                }
            if self.base_url.startswith(("http://127.0.0.1", "http://localhost")):
                payload["messages"][-1]["content"] += (
                    "\n\n只输出一个可被 JSON.parse 直接解析的 JSON 对象，不要 Markdown 代码块。"
                    "输出必须满足以下 JSON Schema：\n" + json.dumps(json_schema, ensure_ascii=False)
                )

        async def call() -> str:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            async with httpx.AsyncClient(timeout=httpx.Timeout(240)) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(item.get("text", "") for item in content)
                if not content:
                    raise RuntimeError("Model returned an empty structured response")
                return str(content)

        task = asyncio.create_task(call())
        self._active[request_id] = task
        try:
            return await task
        finally:
            self._active.pop(request_id, None)

    async def cancel(self, request_id: str) -> bool:
        task = self._active.get(request_id)
        if task is None:
            return False
        task.cancel()
        return True

    async def version_report(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "adapter": "openai-compatible",
            "model": self.model,
            "base_url": self.base_url,
        }


class LocalAudioHttpProvider(
    TtsProvider,
    MusicProvider,
    SfxProvider,
    AsrProvider,
    AudioEnhancementProvider,
):
    """Adapter for fixed, app-managed local model worker endpoints."""

    def __init__(
        self,
        provider_id: str,
        kind: ProviderKind,
        base_url: str,
        model: str,
        revision: str,
        options: dict[str, Any] | None = None,
    ):
        self.id = provider_id
        self.kind = kind
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.revision = revision
        self.options = options or {}
        self._active: dict[str, asyncio.Task[Any]] = {}

    @staticmethod
    def _local_model_reference(repository: str) -> str:
        candidate = (
            Path.home()
            / ".cache/modelscope/models"
            / repository.replace("/", "--")
            / "snapshots/master"
        )
        if (candidate / "model.safetensors").is_file():
            return str(candidate)
        return repository

    async def health_check(self) -> ProviderHealth:
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(f"{self.base_url}/health")
                if response.status_code == 404:
                    response = await client.get(f"{self.base_url}/v1/models")
            healthy = response.is_success
            if healthy:
                with suppress(ValueError):
                    status = response.json()
                    if isinstance(status, dict) and status.get("ready") is False:
                        healthy = False
            return ProviderHealth(
                healthy=healthy,
                message="Local model worker" if healthy else f"HTTP {response.status_code}",
                version=self.revision,
            )
        except httpx.HTTPError as error:
            return ProviderHealth(healthy=False, message=str(error), version=self.revision)

    def capabilities(self) -> ProviderCapabilities:
        features = {
            ProviderKind.TTS: ["voice-design", "voice-clone", "custom-voice"],
            ProviderKind.MUSIC: ["instrumental", "seed"],
            ProviderKind.SFX: ["text-to-audio", "seed"],
            ProviderKind.ASR: ["transcription", "timestamps"],
            ProviderKind.ENHANCEMENT: ["speech-enhancement", "48khz", "mlx"],
        }.get(self.kind, [])
        return ProviderCapabilities(
            kind=self.kind,
            languages=["zh-CN", "en-US"] if self.kind == ProviderKind.TTS else ["*"],
            features=features,
            local=True,
            supports_seed=True,
            supports_negative_prompt=bool(self.options.get("native_negative_prompt")),
            max_duration_seconds=(
                float(self.options.get("max_duration_seconds", 180))
                if self.kind == ProviderKind.MUSIC
                else None
            ),
        )

    async def _post_file(
        self, request_id: str, endpoint: str, payload: dict[str, Any], output_path: Path
    ) -> Path:
        if self.options.get("supports_cancel_endpoint"):
            payload["_request_id"] = request_id
        configured_timeout = float(self.options.get("request_timeout_seconds", 900))
        request_timeout = None if configured_timeout <= 0 else max(10.0, configured_timeout)

        async def call() -> Path:
            async with httpx.AsyncClient(timeout=httpx.Timeout(request_timeout)) as client:
                response = await client.post(f"{self.base_url}{endpoint}", json=payload)
                response.raise_for_status()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(response.content)
                return output_path

        task = asyncio.create_task(call())
        self._active[request_id] = task
        try:
            return await task
        finally:
            self._active.pop(request_id, None)

    async def request_status(self, request_id: str) -> dict[str, Any] | None:
        if not self.options.get("supports_request_status"):
            return None
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                response = await client.get(
                    f"{self.base_url}/v1/requests/{quote(request_id, safe='')}"
                )
            if response.status_code == 404:
                return {"state": "unknown", "running": False}
            response.raise_for_status()
            payload = response.json()
            return payload if isinstance(payload, dict) else None
        except (httpx.HTTPError, ValueError):
            return None

    async def generate(self, **kwargs: Any) -> Any:
        request_id = kwargs.pop("request_id")
        output_path = kwargs.pop("output_path", None)
        if self.kind == ProviderKind.ENHANCEMENT:
            audio_path = kwargs.pop("audio_path")
            async with httpx.AsyncClient(timeout=httpx.Timeout(900)) as client:
                with audio_path.open("rb") as audio:
                    response = await client.post(
                        f"{self.base_url}/v1/audio/enhancements",
                        files={"file": (audio_path.name, audio, "audio/wav")},
                    )
                response.raise_for_status()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(response.content)
                return output_path
        if self.kind == ProviderKind.ASR:
            audio_path = kwargs.pop("audio_path")
            kwargs.setdefault("word_timestamps", "true")
            kwargs.setdefault("timestamp_granularities", "word")
            kwargs.setdefault("response_format", "verbose_json")
            async with httpx.AsyncClient(timeout=httpx.Timeout(600)) as client:
                with audio_path.open("rb") as audio:
                    response = await client.post(
                        f"{self.base_url}/v1/audio/transcriptions",
                        files={"file": (audio_path.name, audio, "audio/wav")},
                        data={"model": self._local_model_reference(self.model), **kwargs},
                    )
                response.raise_for_status()
                return response.json()
        endpoint = {
            ProviderKind.TTS: "/v1/audio/speech",
            ProviderKind.MUSIC: "/v1/audio/music-generations",
            ProviderKind.SFX: "/v1/audio/sound-effects",
        }[self.kind]
        if self.kind == ProviderKind.TTS:
            payload = self._tts_payload(kwargs)
        else:
            negative_prompt = kwargs.pop("negative_prompt", None)
            payload = {"model": self.model, **kwargs}
            if negative_prompt and self.options.get("native_negative_prompt"):
                payload["negative_prompt"] = negative_prompt
        return await self._post_file(request_id, endpoint, payload, output_path)

    def _tts_payload(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        text = str(kwargs.pop("text"))
        voice = kwargs.pop("voice", {}) or {}
        performance = str(kwargs.pop("performance", "neutral"))
        language = str(kwargs.pop("language", "zh-CN"))
        kwargs.pop("seed", None)
        expected_duration_ms = int(kwargs.pop("expected_duration_ms", 8_000) or 8_000)
        max_audio_ms = int(
            kwargs.pop("max_audio_ms", min(30_000, expected_duration_ms * 2 + 1_500))
        )
        attempt = int(kwargs.pop("attempt", 1))
        max_tokens = max(32, min(384, math.ceil(max_audio_ms / 1000 * 12.5) + 8))
        description = str(voice.get("description", "")).strip()
        performance_notes = {
            "neutral": "自然、清晰、克制",
            "happy": "愉快但不过度夸张",
            "angry": "压住怒意，语气有力量",
            "sad": "低落、含蓄，保留可懂度",
            "fear": "紧张、呼吸略急促",
            "whisper": "轻声低语，贴近听者",
        }
        reference_audio = voice.get("reference_audio")
        reference_text = voice.get("reference_text")
        mode = str(voice.get("mode", "designed"))
        payload: dict[str, Any] = {
            "model": self._local_model_reference(self.model),
            "input": text,
            "response_format": "wav",
            "lang_code": "chinese" if language.lower().startswith("zh") else "english",
            "max_tokens": max_tokens,
            "temperature": 0.7 if attempt == 1 else 0.82,
            "top_p": 0.95 if attempt == 1 else 0.9,
            "top_k": 40,
            "repetition_penalty": 1.0 if attempt == 1 else 1.1,
        }
        if mode == "preset" and voice.get("preset_name"):
            payload["model"] = self._local_model_reference(
                str(self.options.get("custom_voice_model", self.model))
            )
            payload["voice"] = voice["preset_name"]
            payload["instruct"] = performance_notes.get(performance, performance)
        elif reference_audio and reference_text:
            payload["ref_audio"] = str(reference_audio)
            payload["ref_text"] = str(reference_text)
        else:
            payload["model"] = self._local_model_reference(
                str(self.options.get("voice_design_model", self.model))
            )
            base_description = description or "自然可信的中文广播剧声音，吐字清楚，音色稳定"
            payload["instruct"] = (
                f"{base_description}；{performance_notes.get(performance, performance)}；"
                "避免播音腔和夸张语调。"
            )
        return payload

    async def cancel(self, request_id: str) -> bool:
        task = self._active.get(request_id)
        if task is None:
            return False
        task.cancel()
        if self.options.get("supports_cancel_endpoint"):
            with suppress(httpx.HTTPError):
                async with httpx.AsyncClient(timeout=3) as client:
                    await client.delete(f"{self.base_url}/v1/requests/{quote(request_id, safe='')}")
        return True

    async def speaker_embedding(self, *, request_id: str, audio_path: Path) -> list[float] | None:
        if self.kind != ProviderKind.ASR:
            return None
        embedding_base_url = str(
            self.options.get("speaker_embedding_base_url", self.base_url)
        ).rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(240)) as client:
                with audio_path.open("rb") as audio:
                    response = await client.post(
                        f"{embedding_base_url}/v1/audio/speaker-embeddings",
                        files={"file": (audio_path.name, audio, "audio/wav")},
                    )
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                return list(response.json()["embedding"])
        except httpx.HTTPError:
            return None

    async def version_report(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "adapter": "local-audio-http",
            "model": self.model,
            "revision": self.revision,
            "base_url": self.base_url,
        }
