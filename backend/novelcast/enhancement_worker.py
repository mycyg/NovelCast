from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response


def create_enhancement_app(model_path: Path) -> FastAPI:
    required = [model_path / "config.json", model_path / "model.safetensors"]
    app = FastAPI(title="NovelCast speech enhancement worker", docs_url=None, redoc_url=None)
    gate = asyncio.Lock()
    loaded: dict[str, object] = {}

    def ready() -> bool:
        return all(path.is_file() for path in required)

    def model():
        current = loaded.get("model")
        if current is None:
            from mlx_audio.sts.models.mossformer2_se.model import MossFormer2SEModel

            current = MossFormer2SEModel.from_pretrained(str(model_path))
            current.eval()
            loaded["model"] = current
        return current

    def enhance_sync(source: Path):
        return model().enhance(str(source))

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok" if ready() else "unavailable",
            "ready": ready(),
            "model": str(model_path),
            "loaded": "model" in loaded,
        }

    @app.get("/v1/models")
    async def models() -> dict[str, object]:
        return {"data": [{"id": "starkdmi/MossFormer2-SE-fp16", "object": "model"}]}

    @app.post("/v1/audio/enhancements")
    async def enhance(file: UploadFile) -> Response:
        if not ready():
            raise HTTPException(status_code=503, detail="Speech enhancement snapshot is incomplete")
        work_dir = Path(tempfile.mkdtemp(prefix="novelcast-enhancement-"))
        source = work_dir / "input.wav"
        output = work_dir / "enhanced.wav"
        try:
            source.write_bytes(await file.read())
            async with gate:
                enhanced = await asyncio.to_thread(enhance_sync, source)
            samples = np.asarray(enhanced, dtype=np.float32).squeeze()
            if samples.ndim != 1 or not samples.size:
                raise HTTPException(status_code=500, detail="Enhancement model returned no audio")
            sf.write(output, np.clip(samples, -1.0, 1.0), 48_000, subtype="PCM_24")
            return Response(content=output.read_bytes(), media_type="audio/wav")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    return app


def run_enhancement_worker(model_path: Path, host: str, port: int) -> None:
    uvicorn.run(
        create_enhancement_app(model_path),
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
