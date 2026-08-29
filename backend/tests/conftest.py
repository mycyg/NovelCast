from __future__ import annotations

from pathlib import Path

import pytest
from novelcast.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "runtime",
        auth_token="test-session-token",
        fake_providers=True,
        worker_poll_seconds=0.01,
        model_catalog=Path("models/catalog.json").resolve(),
    )


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-session-token"}
