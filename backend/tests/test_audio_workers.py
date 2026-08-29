from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from novelcast.music3_worker import _instrumental_lyrics, create_music3_app
from novelcast.speaker_embedding_worker import _speechbrain_fbank


def test_speechbrain_fbank_shape_and_sentence_mean(tmp_path: Path) -> None:
    matrix = np.ones((80, 201), dtype=np.float32)
    matrix_path = tmp_path / "fbank.bin"
    matrix.tofile(matrix_path)
    time = np.arange(16_000, dtype=np.float32) / 16_000
    audio = np.sin(2 * np.pi * 220 * time).astype(np.float32)

    features = _speechbrain_fbank(audio, 16_000, matrix_path)

    assert features.shape == (1, 101, 80)
    assert np.isfinite(features).all()
    assert np.max(np.abs(features.mean(axis=1))) < 1e-4


def test_music3_worker_stays_offline_until_snapshot_is_complete(tmp_path: Path) -> None:
    with TestClient(create_music3_app(tmp_path / "music3")) as client:
        health = client.get("/health").json()

    assert health["status"] == "unavailable"
    assert health["ready"] is False
    assert _instrumental_lyrics("[Intro]\n(instrumental)") == "[instrumental]"
