from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


class AudioGenerationRequest(BaseModel):
    model: str = "stabilityai/stable-audio-3-optimized"
    prompt: str = Field(min_length=1, max_length=2_000)
    negative_prompt: str = ""
    duration_seconds: float = Field(default=2.5, ge=0.25, le=120)
    seed: int = 0
    request_id: str = Field(default="request", alias="_request_id")


def create_stable_audio_app(runtime: Path) -> FastAPI:
    runtime_path = runtime / "optimized/mlx"
    python = runtime_path / ".venv/bin/python"
    script = runtime_path / "scripts/sa3_mlx.py"
    required = [
        runtime_path / "models/mlx/dit_sm-music_f16.npz",
        runtime_path / "models/mlx/dit_sm-sfx_f16.npz",
        runtime_path / "models/mlx/same_s_decoder_f32.npz",
        runtime_path / "models/mlx/same_s_encoder_f32.npz",
        runtime_path / "models/mlx/t5gemma_f16.npz",
    ]
    app = FastAPI(title="NovelCast Stable Audio worker", docs_url=None, redoc_url=None)
    active: dict[str, asyncio.subprocess.Process] = {}
    gate = asyncio.Lock()

    def ready() -> bool:
        return python.is_file() and script.is_file() and all(path.is_file() for path in required)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok" if ready() else "unavailable", "ready": ready()}

    @app.get("/v1/models")
    async def models() -> dict[str, object]:
        return {
            "data": [
                {"id": "stabilityai/stable-audio-3-sm-music", "object": "model"},
                {"id": "stabilityai/stable-audio-3-sm-sfx", "object": "model"},
            ]
        }

    async def generate(body: AudioGenerationRequest, *, variant: str) -> Response:
        if not ready():
            raise HTTPException(status_code=503, detail="Stable Audio runtime is incomplete")
        work_dir = Path(tempfile.mkdtemp(prefix="novelcast-stable-audio-"))
        output = work_dir / "generated.wav"
        negative = (
            "vocals, singing, speech, spoken words, lyrics, humming, chanting, choir, "
            "whispering, breathing, vocal chops, onomatopoeia, intelligible syllables"
            if variant == "sm-music"
            else "music, melody, singing, speech, spoken words"
        )
        if body.negative_prompt.strip():
            negative = f"{negative}, {body.negative_prompt.strip()}"
        command = [
            str(python),
            str(script),
            "--prompt",
            body.prompt,
            "--negative-prompt",
            negative,
            "--cfg",
            "2.0",
            "--dit",
            variant,
            "--decoder",
            "same-s",
            "--seconds",
            str(body.duration_seconds),
            "--steps",
            "8",
            "--seed",
            str(body.seed),
            "--out",
            str(output),
        ]
        environment = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        async with gate:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=runtime_path,
                env=environment,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            active[body.request_id] = process
            try:
                _, stderr = await asyncio.wait_for(process.communicate(), timeout=900)
            except TimeoutError as error:
                process.terminate()
                await process.wait()
                raise HTTPException(status_code=504, detail="Audio generation timed out") from error
            finally:
                active.pop(body.request_id, None)
        try:
            if process.returncode or not output.is_file():
                message = stderr.decode("utf-8", errors="replace").strip().splitlines()
                detail = message[-1][:400] if message else "Stable Audio generation failed"
                raise HTTPException(status_code=500, detail=detail)
            return Response(content=output.read_bytes(), media_type="audio/wav")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    @app.post("/v1/audio/sound-effects")
    async def sound_effect(body: AudioGenerationRequest) -> Response:
        return await generate(body, variant="sm-sfx")

    @app.post("/v1/audio/music-generations")
    async def music(body: AudioGenerationRequest) -> Response:
        return await generate(body, variant="sm-music")

    @app.delete("/v1/requests/{request_id}", status_code=204)
    async def cancel(request_id: str) -> None:
        process = active.get(request_id)
        if process is not None and process.returncode is None:
            process.terminate()

    return app


def run_stable_audio_worker(runtime: Path, host: str, port: int) -> None:
    uvicorn.run(
        create_stable_audio_app(runtime),
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
