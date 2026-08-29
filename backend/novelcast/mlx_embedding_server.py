from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]


def create_embedding_app(model_name: str) -> FastAPI:
    state: dict[str, Any] = {"model": None, "tokenizer": None}
    gate = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        from mlx_lm import load

        model, tokenizer = await asyncio.to_thread(load, model_name)
        state.update(model=model, tokenizer=tokenizer)
        yield
        state.clear()

    app = FastAPI(title="NovelCast MLX Embedding Worker", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": model_name}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/embeddings")
    async def embeddings(body: EmbeddingRequest) -> dict[str, Any]:
        texts = [body.input] if isinstance(body.input, str) else body.input
        async with gate:
            vectors = await asyncio.to_thread(
                _embed_batch,
                state["model"],
                state["tokenizer"],
                texts,
            )
        return {
            "object": "list",
            "model": model_name,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(vectors)
            ],
        }

    return app


def _embed_batch(model: Any, tokenizer: Any, texts: list[str]) -> list[list[float]]:
    import mlx.core as mx
    import numpy as np

    vectors: list[list[float]] = []
    for text in texts:
        token_ids = tokenizer.encode(text, add_special_tokens=True)[:8192]
        if not token_ids:
            token_ids = [tokenizer.eos_token_id]
        hidden = model.model(mx.array([token_ids]))
        vector = hidden[0, -1].astype(mx.float32)
        vector = vector / mx.maximum(mx.linalg.norm(vector), mx.array(1e-12))
        mx.eval(vector)
        vectors.append(np.asarray(vector, dtype=np.float32).tolist())
    return vectors


def run_embedding_server(model_name: str, host: str, port: int) -> None:
    uvicorn.run(
        create_embedding_app(model_name),
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
