"""Idempotent SQLite schema initialization with safe Phase 1 -> Phase 2 migration."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.base import Base
from app.database.migration import apply_phase2_schema_upgrades, migrate_legacy_database_file
from app.database.models import AppMetadata
from app.database.session import get_engine

logger = logging.getLogger("faceprint.database")

SCHEMA_VERSION = "2.0.0-phase2"
_last_migration_status: str = "not_run"


def get_last_migration_status() -> str:
    return _last_migration_status


def init_database(engine: Engine | None = None) -> None:
    global _last_migration_status

    if engine is None:
        settings = get_settings()
        _last_migration_status = migrate_legacy_database_file(
            settings.legacy_database_path,
            settings.database_path,
        )
        if not settings.data_dir_outside_cloud_sync:
            logger.warning(
                "Configured data directory %s appears to be inside a cloud-synced folder!",
                settings.data_dir,
            )

    target_engine = engine or get_engine()
    from app.database import models  # noqa: F401

    apply_phase2_schema_upgrades(target_engine)
    Base.metadata.create_all(bind=target_engine)

    now = datetime.now(timezone.utc).isoformat()
    with Session(target_engine) as session:
        version_row = session.get(AppMetadata, "schema_version")
        if version_row is None:
            session.add(AppMetadata(key="schema_version", value=SCHEMA_VERSION))
        elif version_row.value != SCHEMA_VERSION:
            version_row.value = SCHEMA_VERSION

        init_row = session.get(AppMetadata, "initialized_at")
        if init_row is None:
            session.add(AppMetadata(key="initialized_at", value=now))
        session.commit()

    logger.info("Database initialized (schema_version=%s)", SCHEMA_VERSION)
