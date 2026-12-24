"""Reproducible downloader and verifier for official OpenCV Zoo ONNX models.

Downloads YuNet (face detection) and SFace (face recognition) into models/,
verifies they are genuine binary ONNX files (not Git LFS pointers or HTML),
tests loading them through OpenCV on CPU, and writes models/manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"

sys.path.insert(0, str(BACKEND_DIR))

from app.vision.model_loader import (  # noqa: E402
    HTML_PREFIXES,
    LFS_PREFIX,
    compute_sha256,
    verify_opencv_load,
)
from app.vision.model_registry import MODEL_REGISTRY, ModelSpec  # noqa: E402


def _validate_binary(path: Path, min_expected_bytes: int) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, "File missing after download"
    size = path.stat().st_size
    if size < min_expected_bytes:
        return False, f"File too small ({size} bytes < {min_expected_bytes} bytes expected)"
    with path.open("rb") as fh:
        header = fh.read(256)
    if header.startswith(LFS_PREFIX):
        return False, "Downloaded file is a Git LFS pointer, not binary weights"
    header_lower = header.lstrip().lower()
    if any(header_lower.startswith(prefix) for prefix in HTML_PREFIXES):
        return False, "Downloaded file is HTML/XML, not binary weights"
    return True, None


def _download_url(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "FACEPRINT-ModelDownloader/1.0 (Academic Local-First Project)"},
    )
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=120) as response, tmp_path.open("wb") as out:
        total = 0
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    tmp_path.replace(dest)
    print(f"    Downloaded {total:,} bytes")


def _ensure_model(spec: ModelSpec) -> dict:
    dest = MODELS_DIR / spec.filename
    used_url = spec.source_url

    if dest.is_file():
        ok, _ = _validate_binary(dest, spec.min_expected_bytes)
        if ok:
            print(f"[SKIP] {spec.display_name}: valid binary already present at models/{spec.filename}")
        else:
            print(f"[RETRY] {spec.display_name}: existing file failed integrity check, re-downloading...")
            dest.unlink(missing_ok=True)

    if not dest.is_file():
        last_error: str | None = None
        for candidate_url in (spec.source_url, spec.fallback_url):
            try:
                print(f"[GET] {spec.display_name} from {candidate_url}")
                _download_url(candidate_url, dest)
                ok, reason = _validate_binary(dest, spec.min_expected_bytes)
                if ok:
                    used_url = candidate_url
                    last_error = None
                    break
                last_error = reason
                dest.unlink(missing_ok=True)
                print(f"    Integrity check failed: {reason}")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = str(exc)
                dest.unlink(missing_ok=True)
                print(f"    Download failed: {exc}")

        if last_error is not None:
            raise RuntimeError(f"Could not download valid {spec.display_name}: {last_error}")

    size_bytes = dest.stat().st_size
    sha256 = compute_sha256(dest)
    load_status, load_error = verify_opencv_load(spec, dest)

    print(f"    Size:    {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"    SHA-256: {sha256}")
    print(f"    License: {spec.license}")
    print(f"    OpenCV:  {load_status}" + (f" ({load_error})" if load_error else ""))

    return {
        "key": spec.key,
        "display_name": spec.display_name,
        "role": spec.role,
        "filename": spec.filename,
        "source_repo": spec.source_repo,
        "source_url": used_url,
        "license": spec.license,
        "file_size_bytes": size_bytes,
        "sha256": sha256,
        "opencv_load_status": load_status,
        "opencv_error": load_error,
    }


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import cv2

        opencv_version = cv2.__version__
    except Exception as exc:
        print(f"[ERROR] OpenCV is required to verify models: {exc}", file=sys.stderr)
        return 1

    print(f"FACEPRINT Model Setup — OpenCV {opencv_version}")
    entries: dict[str, dict] = {}
    all_loaded = True

    for spec in MODEL_REGISTRY:
        info = _ensure_model(spec)
        entries[spec.key] = info
        if info["opencv_load_status"] != "loaded":
            all_loaded = False

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "opencv_version": opencv_version,
        "models": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {MANIFEST_PATH.relative_to(PROJECT_ROOT).as_posix()}")

    if not all_loaded:
        print("[WARN] One or more models failed OpenCV load verification.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
