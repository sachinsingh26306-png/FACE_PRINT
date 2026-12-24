"""System diagnostics and runtime environment schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class OperatingSystemInfo(BaseModel):
    system: str
    release: str
    version: str
    architecture: str
    machine: str


class HardwareInfo(BaseModel):
    cpu_model: str | None
    physical_cores: int | None
    logical_cores: int | None
    ram_total_gb: float | None
    ram_available_gb: float | None
    ram_used_percent: float | None
    disk_total_gb: float | None
    disk_free_gb: float | None
    gpu_name: str | None
    inference_mode: Literal["cpu"]


class DependencyStatus(BaseModel):
    name: str
    import_name: str
    installed: bool
    version: str | None
    note: str | None = None


class DatabaseSummary(BaseModel):
    engine: str
    path: str
    outside_cloud_sync: bool = True
    migration_status: str = "not_run"
    connected: bool
    schema_version: str | None
    file_size_bytes: int | None
    tables: dict[str, int]
    planned_tables: list[str]


class SystemInfoResponse(BaseModel):
    app_name: str
    app_version: str
    phase: int
    python_version: str
    python_executable_in_venv: bool
    local_processing_only: bool
    os: OperatingSystemInfo
    hardware: HardwareInfo
    dependencies: list[DependencyStatus]
    database: DatabaseSummary
    timestamp: datetime
