"""Isolated experimental database inspection and consent-authorized cloning from stable V1.

The stable V1 database (%LOCALAPPDATA%\\FACEPRINT\\faceprint.db) is ALWAYS opened read-only
when inspected or used as a sqlite3.Connection.backup() source. It is never modified.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import is_cloud_synced_path
from app.database.backup import create_database_backup, run_integrity_check

logger = logging.getLogger("faceprint.database.experimental")


def _read_db_counts_readonly(db_path: Path) -> dict | None:
    if not db_path.is_file():
        return None
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        p_cnt = conn.execute("SELECT COUNT(*) FROM participants;").fetchone()[0] if "participants" in tables else 0
        s_cnt = conn.execute("SELECT COUNT(*) FROM enrollment_sessions;").fetchone()[0] if "enrollment_sessions" in tables else 0
        e_cnt = conn.execute("SELECT COUNT(*) FROM face_embeddings;").fetchone()[0] if "face_embeddings" in tables else 0
        return {
            "exists": True,
            "file_size_bytes": db_path.stat().st_size,
            "participants": int(p_cnt),
            "sessions": int(s_cnt),
            "embeddings": int(e_cnt),
        }
    except sqlite3.Error as exc:
        logger.warning("Read-only inspection failed for %s: %s", db_path.name, exc)
        return {"exists": True, "error": str(exc), "participants": 0, "sessions": 0, "embeddings": 0}
    finally:
        conn.close()


def get_experimental_status(
    *,
    experimental_db_path: Path,
    experimental_data_dir: Path,
    stable_v1_db_path: Path,
    experimental_mode: bool = True,
) -> dict:
    """Return isolation status and metadata-only counts for experimental vs V1 databases."""
    exp_resolved = experimental_db_path.resolve()
    v1_resolved = stable_v1_db_path.resolve()
    isolated = exp_resolved != v1_resolved
    exp_counts = _read_db_counts_readonly(experimental_db_path) or {
        "exists": False,
        "file_size_bytes": 0,
        "participants": 0,
        "sessions": 0,
        "embeddings": 0,
    }
    v1_counts = _read_db_counts_readonly(stable_v1_db_path) or {
        "exists": False,
        "file_size_bytes": 0,
        "participants": 0,
        "sessions": 0,
        "embeddings": 0,
    }
    return {
        "experimental_mode": experimental_mode,
        "isolated_from_v1": isolated,
        "outside_cloud_sync": not is_cloud_synced_path(experimental_data_dir),
        "experimental_database_path": str(experimental_db_path),
        "stable_v1_database_path": str(stable_v1_db_path),
        "experimental": exp_counts,
        "stable_v1": v1_counts,
        "can_clone_from_v1": isolated and bool(v1_counts.get("exists")) and not bool(v1_counts.get("error")),
    }


def clone_v1_database_to_experimental(
    *,
    stable_v1_db_path: Path,
    experimental_db_path: Path,
    experimental_data_dir: Path,
    confirm_consent: bool = False,
) -> dict:
    """Create a consistent copy of V1 SQLite DB into the experimental DB via sqlite3.backup().

    Refuses to run without explicit consent or if source and destination resolve to the same file.
    Opens the V1 database strictly in read-only URI mode.
    """
    if not confirm_consent:
        raise ValueError(
            "Explicit consent confirmation (confirm_consent=true) is required to copy the stable V1 dataset."
        )

    if not stable_v1_db_path.is_file():
        raise FileNotFoundError("Stable V1 database file was not found.")

    if stable_v1_db_path.resolve() == experimental_db_path.resolve():
        raise RuntimeError(
            "Safety block: experimental database path resolves to the same file as stable V1."
        )

    experimental_data_dir.mkdir(parents=True, exist_ok=True)

    # Preserve existing experimental DB before replacing it
    safety_backup = None
    if experimental_db_path.is_file():
        try:
            counts = _read_db_counts_readonly(experimental_db_path)
            if counts and counts.get("participants", 0) > 0:
                safety_backup = create_database_backup(
                    experimental_db_path, experimental_data_dir, reason="pre_v1_clone"
                )
        except Exception as exc:
            logger.warning("Pre-clone safety backup skipped: %s", exc)

    # Open V1 strictly read-only so it can never be mutated
    src_uri = f"file:{stable_v1_db_path.resolve().as_posix()}?mode=ro"
    src = sqlite3.connect(src_uri, uri=True, timeout=10.0)
    dst = sqlite3.connect(str(experimental_db_path), timeout=10.0)
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()

    integrity = run_integrity_check(experimental_db_path)
    if not integrity["ok"]:
        raise RuntimeError(f"Cloned experimental database failed integrity check: {integrity}")

    counts = _read_db_counts_readonly(experimental_db_path)
    logger.info(
        "Cloned V1 dataset into isolated experimental DB (participants=%s, sessions=%s, embeddings=%s)",
        counts.get("participants") if counts else 0,
        counts.get("sessions") if counts else 0,
        counts.get("embeddings") if counts else 0,
    )
    return {
        "cloned": True,
        "cloned_at": datetime.now(timezone.utc).isoformat(),
        "experimental_database_path": str(experimental_db_path),
        "safety_backup": safety_backup["filename"] if safety_backup else None,
        "integrity_ok": True,
        "counts": counts,
    }
