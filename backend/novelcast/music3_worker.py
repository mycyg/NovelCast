from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


class MusicGenerationRequest(BaseModel):
    model: str = "mlx-community/MiniMax-Music3-8bit"
    prompt: str = Field(min_length=1, max_length=4_000)
    lyrics: str = "[instrumental]"
    negative_prompt: str = ""
    duration_seconds: float = Field(default=12.0, ge=1.0, le=180.0)
    steps: int = Field(default=30, ge=4, le=100)
    seed: int = 0
    request_id: str = Field(default="request", alias="_request_id")


def _instrumental_lyrics(value: str) -> str:
    lowered = value.casefold()
    remainder = lowered
    for token in ("instrumental", "intro", "[", "]", "(", ")", "\n", "\r", "\t", " "):
        remainder = remainder.replace(token, "")
    return "[instrumental]" if "instrumental" in lowered and not remainder else value


def _instrumental_caption(prompt: str, negative_prompt: str) -> str:
    constraints = negative_prompt.strip()
    if not constraints:
        return prompt
    return (
        f"{prompt}\nVocal Details: None. Strictly instrumental. "
        f"Exclude all of the following: {constraints}."
    )


def _generation_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "run-music3"]
    return [sys.executable, "-m", "novelcast.cli", "run-music3"]


def run_music3_generation(
    *,
    model: Path,
    caption: str,
    lyrics: str,
    duration: float,
    steps: int,
    seed: int,
    output: Path,
) -> None:
    from mlx_audio.music.generate import generate_music

    generate_music(
        caption=caption,
        lyrics=_instrumental_lyrics(lyrics),
        model=model,
        duration=duration,
        steps=steps,
        seed=seed,
        output_path=output,
        verbose=False,
    )


def create_music3_app(model: Path) -> FastAPI:
    required = [
        model / "config.json",
        model / "model-00001-of-00003.safetensors",
        model / "model-00002-of-00003.safetensors",
        model / "model-00003-of-00003.safetensors",
        model / "model.safetensors.index.json",
        model / "tokenizer/tokenizer.json",
    ]
    app = FastAPI(title="NovelCast Music3 worker", docs_url=None, redoc_url=None)
    active: dict[str, tuple[asyncio.subprocess.Process, float]] = {}
    gate = asyncio.Lock()

    def ready() -> bool:
        return all(path.is_file() for path in required)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok" if ready() else "unavailable",
            "ready": ready(),
            "model": str(model),
        }

    @app.get("/v1/models")
    async def models() -> dict[str, object]:
        return {"data": [{"id": "mlx-community/MiniMax-Music3-8bit", "object": "model"}]}

    @app.get("/v1/requests/{request_id}")
    async def request_status(request_id: str) -> dict[str, object]:
        running = active.get(request_id)
        if running is None:
            raise HTTPException(status_code=404, detail="Music request is not active")
        process, started_at = running
        return {
            "request_id": request_id,
            "state": "running" if process.returncode is None else "finishing",
            "running": process.returncode is None,
            "pid": process.pid,
            "elapsed_seconds": round(max(0.0, time.monotonic() - started_at), 1),
        }

    @app.post("/v1/audio/music-generations")
    async def generate(body: MusicGenerationRequest) -> Response:
        if not ready():
            raise HTTPException(status_code=503, detail="Music3 model snapshot is incomplete")
        work_dir = Path(tempfile.mkdtemp(prefix="novelcast-music3-"))
        output = work_dir / "generated.wav"
        command = [
            *_generation_command(),
            "--model",
            str(model),
            "--caption",
            _instrumental_caption(body.prompt, body.negative_prompt),
            "--lyrics",
            _instrumental_lyrics(body.lyrics),
            "--duration",
            str(body.duration_seconds),
            "--steps",
            str(body.steps),
            "--seed",
            str(body.seed),
            "--output",
            str(output),
        ]
        environment = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        async with gate:
            process = await asyncio.create_subprocess_exec(
                *command,
                env=environment,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            active[body.request_id] = (process, time.monotonic())
            try:
                _, stderr = await process.communicate()
            finally:
                active.pop(body.request_id, None)
        try:
            if process.returncode or not output.is_file():
                messages = stderr.decode("utf-8", errors="replace").strip().splitlines()
                detail = messages[-1][:500] if messages else "Music3 generation failed"
                raise HTTPException(status_code=500, detail=detail)
            return Response(content=output.read_bytes(), media_type="audio/wav")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    @app.delete("/v1/requests/{request_id}", status_code=204)
    async def cancel(request_id: str) -> None:
        running = active.get(request_id)
        process = running[0] if running is not None else None
        if process is not None and process.returncode is None:
            process.terminate()

    return app


def run_music3_worker(model: Path, host: str, port: int) -> None:
    uvicorn.run(
        create_music3_app(model),
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
