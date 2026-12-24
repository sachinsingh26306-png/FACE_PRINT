"""Safe SQLite integrity checks and local backup/restore using the SQLite Backup API.

Backups are stored strictly inside %LOCALAPPDATA%\\FACEPRINT\\backups\\ (outside
OneDrive and Git). Existing recovery backups are never deleted automatically.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("faceprint.database.backup")


def get_backups_dir(data_dir: Path) -> Path:
    backups = data_dir / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    return backups


def run_integrity_check(database_path: Path) -> dict:
    """Run SQLite PRAGMA integrity_check and foreign_key_check read-only."""
    if not database_path.is_file():
        return {"ok": False, "detail": "Database file not found.", "foreign_key_issues": []}

    conn = sqlite3.connect(str(database_path), timeout=10.0)
    try:
        rows = conn.execute("PRAGMA integrity_check;").fetchall()
        fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
        messages = [str(r[0]) for r in rows]
        ok = messages == ["ok"] and len(fk_rows) == 0
        return {
            "ok": ok,
            "integrity": messages,
            "foreign_key_issues": [list(r) for r in fk_rows],
            "file_size_bytes": database_path.stat().st_size,
        }
    except sqlite3.Error as exc:
        logger.warning("SQLite integrity check error: %s", exc)
        return {"ok": False, "detail": str(exc), "foreign_key_issues": []}
    finally:
        conn.close()


def create_database_backup(database_path: Path, data_dir: Path, *, reason: str = "manual") -> dict:
    """Create a consistent point-in-time SQLite backup using sqlite3.Connection.backup."""
    if not database_path.is_file():
        raise FileNotFoundError("Source database file does not exist.")

    backups_dir = get_backups_dir(data_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_reason = "".join(c for c in reason if c.isalnum() or c in ("-", "_"))[:24] or "manual"
    target = backups_dir / f"faceprint_{safe_reason}_{stamp}.db"
    suffix = 1
    while target.exists():
        target = backups_dir / f"faceprint_{safe_reason}_{stamp}_{suffix}.db"
        suffix += 1

    src = sqlite3.connect(str(database_path), timeout=10.0)
    dst = sqlite3.connect(str(target), timeout=10.0)
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()

    check = run_integrity_check(target)
    if not check["ok"]:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Backup integrity verification failed: {check}")

    logger.info("Created verified SQLite backup: %s (%d bytes)", target.name, target.stat().st_size)
    return {
        "filename": target.name,
        "size_bytes": target.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "integrity_ok": True,
    }


def list_database_backups(data_dir: Path) -> list[dict]:
    backups_dir = data_dir / "backups"
    if not backups_dir.is_dir():
        return []
    files = sorted(backups_dir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "filename": f.name,
            "size_bytes": f.stat().st_size,
            "modified_at": datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat(),
        }
        for f in files
    ]


def restore_database_backup(
    backup_filename: str,
    database_path: Path,
    data_dir: Path,
    *,
    confirm: bool = False,
) -> dict:
    """Safely restore a verified backup after explicit confirmation.

    Creates a pre-restore safety backup of the current database before replacing it.
    """
    if not confirm:
        raise ValueError("Explicit confirmation (confirm=true) is required to restore a backup.")

    # Prevent path traversal strictly
    if Path(backup_filename).name != backup_filename or not backup_filename.endswith(".db"):
        raise ValueError("Invalid backup filename.")

    backup_path = get_backups_dir(data_dir) / backup_filename
    if not backup_path.is_file():
        raise FileNotFoundError("Requested backup file was not found.")

    backup_check = run_integrity_check(backup_path)
    if not backup_check["ok"]:
        raise RuntimeError(f"Backup file failed integrity check and cannot be restored: {backup_check}")

    safety_backup = None
    if database_path.is_file():
        safety_backup = create_database_backup(database_path, data_dir, reason="pre_restore")

    src = sqlite3.connect(str(backup_path), timeout=10.0)
    dst = sqlite3.connect(str(database_path), timeout=10.0)
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()

    after_check = run_integrity_check(database_path)
    logger.info("Restored SQLite backup %s (integrity_ok=%s)", backup_filename, after_check["ok"])
    return {
        "restored": backup_filename,
        "safety_backup": safety_backup["filename"] if safety_backup else None,
        "integrity_ok": after_check["ok"],
    }
