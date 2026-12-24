"""Application configuration with cloud-sync-safe local biometric storage."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

_CLOUD_SYNC_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "iclouddrive")


def _resolve_project_root() -> Path:
    # backend/app/core/config.py -> core -> app -> backend -> FACEPRINT
    return Path(__file__).resolve().parents[3]


def _resolve_stable_v1_data_dir() -> Path:
    """Path to the preserved stable V1 biometric directory (read-only source for opt-in cloning)."""
    override = os.environ.get("FACEPRINT_V1_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "FACEPRINT"
    return Path.home() / ".local" / "share" / "FACEPRINT"


def _resolve_default_data_dir() -> Path:
    """Resolve isolated experimental runtime directory outside cloud-synced folders and V1 data."""
    override = os.environ.get("FACEPRINT_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "FACEPRINT-RESEARCH-LAB"

    # Cross-platform fallback
    return Path.home() / ".local" / "share" / "FACEPRINT-RESEARCH-LAB"


def is_cloud_synced_path(path: Path) -> bool:
    normalized = str(path.resolve()).lower()
    return any(marker in normalized for marker in _CLOUD_SYNC_MARKERS)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FACEPRINT_",
        env_file=_resolve_project_root() / "backend" / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Faceprint API"
    app_version: str = "1.0.0"
    environment: str = "production"
    phase: int = 5

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )

    project_root: Path = Field(default_factory=_resolve_project_root)
    data_dir: Path = Field(default_factory=_resolve_default_data_dir)
    stable_v1_data_dir: Path = Field(default_factory=_resolve_stable_v1_data_dir)
    experimental_mode: bool = True

    @computed_field  # type: ignore[prop-decorator]
    @property
    def stable_v1_database_path(self) -> Path:
        return self.stable_v1_data_dir / "faceprint.db"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def legacy_data_dir(self) -> Path:
        return self.project_root / "data"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def data_dir_outside_cloud_sync(self) -> bool:
        return not is_cloud_synced_path(self.data_dir)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_path(self) -> Path:
        return self.data_dir / "faceprint.db"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def legacy_database_path(self) -> Path:
        return self.legacy_data_dir / "faceprint.db"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.database_path.as_posix()}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def models_manifest_path(self) -> Path:
        return self.models_dir / "manifest.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
