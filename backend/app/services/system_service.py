"""Service collecting actual runtime, hardware, dependency, and database diagnostics."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.init_db import get_last_migration_status
from app.database.models import AppMetadata, EnrollmentSession, FaceEmbedding, FaceImage, Participant
from app.database.session import check_db_connection
from app.schemas.system import (
    DatabaseSummary,
    DependencyStatus,
    HardwareInfo,
    OperatingSystemInfo,
    SystemInfoResponse,
)

TRACKED_DEPENDENCIES: tuple[tuple[str, str, str | None], ...] = (
    ("fastapi", "fastapi", None),
    ("uvicorn", "uvicorn", None),
    ("pydantic", "pydantic", None),
    ("sqlalchemy", "sqlalchemy", None),
    ("numpy", "numpy", None),
    ("pandas", "pandas", None),
    ("scipy", "scipy", None),
    ("scikit-learn", "sklearn", None),
    ("opencv-contrib-python", "cv2", "Single OpenCV distribution (includes contrib modules required by MediaPipe)."),
    ("mediapipe", "mediapipe", "Facial landmark and head-pose estimation backend."),
    ("matplotlib", "matplotlib", None),
    ("seaborn", "seaborn", None),
)

PLANNED_TABLES: list[str] = [
    "comparison_records",
    "analysis_records",
    "model_evaluations",
]


@lru_cache(maxsize=1)
def _detect_cpu_model() -> str | None:
    if platform.system() == "Windows":
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            name = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
            if name:
                return name
        except Exception:
            pass
    return platform.processor() or None


@lru_cache(maxsize=1)
def _detect_gpu_name() -> str | None:
    if platform.system() == "Windows":
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name)",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            name = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
            if name:
                return name
        except Exception:
            pass
    return None


def _read_hardware_info() -> HardwareInfo:
    settings = get_settings()
    physical_cores: int | None = None
    logical_cores: int | None = os.cpu_count()
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    ram_used_percent: float | None = None

    try:
        import psutil

        physical_cores = psutil.cpu_count(logical=False)
        logical_cores = psutil.cpu_count(logical=True) or logical_cores
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_available_gb = round(vm.available / (1024**3), 2)
        ram_used_percent = round(vm.percent, 1)
    except Exception:
        pass

    disk_total_gb: float | None = None
    disk_free_gb: float | None = None
    try:
        usage = shutil.disk_usage(settings.project_root)
        disk_total_gb = round(usage.total / (1024**3), 2)
        disk_free_gb = round(usage.free / (1024**3), 2)
    except Exception:
        pass

    return HardwareInfo(
        cpu_model=_detect_cpu_model(),
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        ram_used_percent=ram_used_percent,
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
        gpu_name=_detect_gpu_name(),
        inference_mode="cpu",
    )


@lru_cache(maxsize=1)
def _check_dependencies() -> tuple[DependencyStatus, ...]:
    results: list[DependencyStatus] = []
    for dist_name, import_name, default_note in TRACKED_DEPENDENCIES:
        try:
            mod = importlib.import_module(import_name)
            try:
                version = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                version = getattr(mod, "__version__", None)
            results.append(
                DependencyStatus(
                    name=dist_name,
                    import_name=import_name,
                    installed=True,
                    version=str(version) if version is not None else None,
                    note=default_note,
                )
            )
        except Exception as exc:
            note = default_note
            if dist_name == "mediapipe":
                note = "Optional landmark mesh backend not installed."
            elif note is None:
                note = str(exc)
            results.append(
                DependencyStatus(
                    name=dist_name,
                    import_name=import_name,
                    installed=False,
                    version=None,
                    note=note,
                )
            )
    return tuple(results)


def _read_database_summary(db: Session) -> DatabaseSummary:
    settings = get_settings()
    connected = check_db_connection()
    schema_version: str | None = None
    tables: dict[str, int] = {
        "participants": 0,
        "enrollment_sessions": 0,
        "face_images": 0,
        "face_embeddings": 0,
    }

    if connected:
        try:
            meta = db.get(AppMetadata, "schema_version")
            schema_version = meta.value if meta else None
            tables["participants"] = int(db.scalar(select(func.count()).select_from(Participant)) or 0)
            tables["enrollment_sessions"] = int(db.scalar(select(func.count()).select_from(EnrollmentSession)) or 0)
            tables["face_images"] = int(db.scalar(select(func.count()).select_from(FaceImage)) or 0)
            tables["face_embeddings"] = int(db.scalar(select(func.count()).select_from(FaceEmbedding)) or 0)
        except Exception:
            connected = False

    file_size = settings.database_path.stat().st_size if settings.database_path.is_file() else None
    try:
        db_display_path = settings.database_path.relative_to(settings.project_root).as_posix()
    except ValueError:
        db_display_path = str(settings.database_path)

    return DatabaseSummary(
        engine="sqlite",
        path=db_display_path,
        outside_cloud_sync=settings.data_dir_outside_cloud_sync,
        migration_status=get_last_migration_status(),
        connected=connected,
        schema_version=schema_version,
        file_size_bytes=file_size,
        tables=tables,
        planned_tables=PLANNED_TABLES,
    )


def get_system_info(db: Session) -> SystemInfoResponse:
    settings = get_settings()
    in_venv = sys.prefix != sys.base_prefix

    return SystemInfoResponse(
        app_name=settings.app_name,
        app_version=settings.app_version,
        phase=settings.phase,
        python_version=platform.python_version(),
        python_executable_in_venv=in_venv,
        local_processing_only=True,
        os=OperatingSystemInfo(
            system=platform.system(),
            release=platform.release(),
            version=platform.version(),
            architecture=platform.architecture()[0],
            machine=platform.machine(),
        ),
        hardware=_read_hardware_info(),
        dependencies=list(_check_dependencies()),
        database=_read_database_summary(db),
        timestamp=datetime.now(timezone.utc),
    )
