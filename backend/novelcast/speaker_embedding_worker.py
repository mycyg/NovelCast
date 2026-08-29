from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import onnxruntime as ort
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from scipy.signal import resample_poly

ort.disable_telemetry_events()


def _speechbrain_fbank(audio: np.ndarray, sample_rate: int, matrix_path: Path) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate != 16_000:
        divisor = math.gcd(sample_rate, 16_000)
        audio = resample_poly(audio, 16_000 // divisor, sample_rate // divisor).astype(np.float32)
    if audio.size < 400:
        audio = np.pad(audio, (0, 400 - audio.size))
    audio = audio[: 16_000 * 30]
    centered = np.pad(audio, (200, 200), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160]
    periodic_hamming = np.hamming(401).astype(np.float32)[:-1]
    spectrum = np.fft.rfft(frames * periodic_hamming, n=400, axis=1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
    matrix = np.fromfile(matrix_path, dtype=np.float32).reshape(80, 201)
    mel = power @ matrix.T
    decibels = 10.0 * np.log10(np.maximum(mel, 1e-10))
    decibels = np.maximum(decibels, float(decibels.max()) - 80.0)
    decibels -= decibels.mean(axis=0, keepdims=True)
    return decibels[np.newaxis, ...].astype(np.float32)


def create_speaker_embedding_app(model_root: Path) -> FastAPI:
    model_path = model_root / "model/ecapa-speaker-v1.onnx"
    matrix_path = model_root / "model/fbank-80x201-f32.bin"
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    # Creating the first session initializes ORT's event pipeline on macOS, so
    # disable it again after initialization as well as at module import time.
    ort.disable_telemetry_events()
    inputs = {item.name: item for item in session.get_inputs()}
    input_name = "features" if "features" in inputs else session.get_inputs()[0].name
    length_name = "feature_lens" if "feature_lens" in inputs else None
    output_name = session.get_outputs()[0].name
    app = FastAPI(title="NovelCast speaker embedding worker", docs_url=None, redoc_url=None)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "dimensions": 192}

    @app.post("/v1/audio/speaker-embeddings")
    async def embedding(file: UploadFile) -> dict[str, object]:
        try:
            audio, sample_rate = sf.read(
                io.BytesIO(await file.read()), dtype="float32", always_2d=False
            )
            features = _speechbrain_fbank(audio, int(sample_rate), matrix_path)
            feed: dict[str, np.ndarray] = {input_name: features}
            if length_name is not None:
                feed[length_name] = np.ones(features.shape[0], dtype=np.float32)
            result = session.run([output_name], feed)[0]
            vector = np.asarray(result, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector))
            if not norm or not np.isfinite(norm):
                raise ValueError("invalid speaker vector")
            normalized = (vector / norm).tolist()
        except (OSError, RuntimeError, ValueError) as error:
            raise HTTPException(status_code=422, detail="无法读取说话人音频") from error
        return {"embedding": normalized, "dimensions": len(normalized)}

    return app


def run_speaker_embedding_worker(model_root: Path, host: str, port: int) -> None:
    uvicorn.run(
        create_speaker_embedding_app(model_root),
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
