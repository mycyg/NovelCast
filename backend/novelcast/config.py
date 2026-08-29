from __future__ import annotations

import secrets
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NOVELCAST_", env_file=".env", extra="ignore")

    data_dir: Path = Field(default=Path("runtime"))
    host: str = "127.0.0.1"
    port: int = 0
    auth_token: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    log_level: str = "INFO"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"
    model_catalog: Path = Field(default=Path("models/catalog.json"))
    fake_providers: bool = False
    worker_poll_seconds: float = 0.15

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.sqlite3"

    def prepare(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
