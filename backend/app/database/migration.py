"""Safe migration helpers for moving Phase 1 SQLite DB out of OneDrive and upgrading schema."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from sqlalchemy import Engine, inspect, text

logger = logging.getLogger("faceprint.database.migration")


def migrate_legacy_database_file(legacy_path: Path, target_path: Path) -> str:
    """Safely copy a legacy Phase 1 database into the cloud-sync-free directory.

    Uses the SQLite backup API to preserve WAL-committed rows without silently
    overwriting an existing target database.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists():
        return "target_already_exists"

    if not legacy_path.is_file():
        return "no_legacy_db"

    src = sqlite3.connect(str(legacy_path))
    dst = sqlite3.connect(str(target_path))
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()

    logger.info(
        "Safely copied Phase 1 SQLite database to %s (source retained untouched at legacy path)",
        target_path,
    )
    return "migrated_from_legacy"


def _existing_columns(engine: Engine, table_name: str) -> set[str]:
    inspector = inspect(engine)
    if table_name not in inspector.get_table_names():
        return set()
    return {col["name"] for col in inspector.get_columns(table_name)}


def apply_phase2_schema_upgrades(engine: Engine) -> None:
    """Add Phase 2 columns to existing Phase 1 tables idempotently."""
    with engine.begin() as conn:
        p_cols = _existing_columns(engine, "participants")
        if p_cols:
            if "representative_embedding_blob" not in p_cols:
                conn.execute(text("ALTER TABLE participants ADD COLUMN representative_embedding_blob BLOB"))
            if "representative_model_version" not in p_cols:
                conn.execute(text("ALTER TABLE participants ADD COLUMN representative_model_version VARCHAR(64)"))
            if "sample_count" not in p_cols:
                conn.execute(text("ALTER TABLE participants ADD COLUMN sample_count INTEGER NOT NULL DEFAULT 0"))

        e_cols = _existing_columns(engine, "face_embeddings")
        if e_cols:
            if "session_id" not in e_cols:
                conn.execute(text("ALTER TABLE face_embeddings ADD COLUMN session_id VARCHAR(36)"))
            if "raw_norm" not in e_cols:
                conn.execute(text("ALTER TABLE face_embeddings ADD COLUMN raw_norm FLOAT"))
            if "pose_category" not in e_cols:
                conn.execute(
                    text("ALTER TABLE face_embeddings ADD COLUMN pose_category VARCHAR(16) NOT NULL DEFAULT 'front'")
                )
            if "quality_score" not in e_cols:
                conn.execute(text("ALTER TABLE face_embeddings ADD COLUMN quality_score FLOAT"))
            if "quality_meta_json" not in e_cols:
                conn.execute(text("ALTER TABLE face_embeddings ADD COLUMN quality_meta_json TEXT"))

            # Ensure face_image_id allows NULL when raw images are not stored permanently
            inspector = inspect(engine)
            col_info = {c["name"]: c for c in inspector.get_columns("face_embeddings")}
            if col_info.get("face_image_id", {}).get("nullable") is False:
                row_count = int(conn.execute(text("SELECT COUNT(*) FROM face_embeddings")).scalar() or 0)
                if row_count == 0:
                    conn.execute(text("DROP TABLE face_embeddings"))
                    logger.info("Recreated empty Phase 1 face_embeddings table with nullable face_image_id")
                else:
                    logger.warning(
                        "face_embeddings contains %d legacy rows with NOT NULL face_image_id; keeping as-is",
                        row_count,
                    )
