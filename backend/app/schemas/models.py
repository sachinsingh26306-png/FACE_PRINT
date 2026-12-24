"""Model verification and status schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class ModelIntegrityCheck(BaseModel):
    exists: bool
    is_binary_size_valid: bool
    not_lfs_pointer: bool
    not_html_response: bool
    checksum_matches_manifest: bool | None


class ModelStatusItem(BaseModel):
    key: str
    display_name: str
    role: str
    filename: str
    relative_path: str
    source_url: str
    source_repo: str
    license: str
    min_expected_bytes: int
    file_size_bytes: int | None
    sha256: str | None
    integrity: ModelIntegrityCheck
    opencv_load_status: Literal["loaded", "missing", "invalid", "error"]
    opencv_error: str | None = None
    ready: bool


class ModelsStatusResponse(BaseModel):
    all_ready: bool
    opencv_version: str | None
    models_directory: str
    manifest_present: bool
    models: list[ModelStatusItem]
    checked_at: datetime
