"""Pretrained model integrity checks and OpenCV CPU loading verification."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from app.schemas.models import ModelIntegrityCheck, ModelStatusItem
from app.vision.model_registry import ModelSpec

logger = logging.getLogger("faceprint.vision.models")

LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
HTML_PREFIXES = (b"<!doctype html", b"<html", b"<?xml")


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_model_file(path: Path, min_expected_bytes: int, expected_sha256: str | None) -> tuple[ModelIntegrityCheck, int | None, str | None]:
    if not path.is_file():
        return (
            ModelIntegrityCheck(
                exists=False,
                is_binary_size_valid=False,
                not_lfs_pointer=False,
                not_html_response=False,
                checksum_matches_manifest=None,
            ),
            None,
            None,
        )

    size_bytes = path.stat().st_size
    with path.open("rb") as fh:
        header = fh.read(256)
    header_lower = header.lstrip().lower()

    not_lfs = not header.startswith(LFS_PREFIX)
    not_html = not any(header_lower.startswith(prefix) for prefix in HTML_PREFIXES)
    size_valid = size_bytes >= min_expected_bytes
    sha256 = compute_sha256(path)
    checksum_match = (sha256 == expected_sha256) if expected_sha256 else None

    return (
        ModelIntegrityCheck(
            exists=True,
            is_binary_size_valid=size_valid,
            not_lfs_pointer=not_lfs,
            not_html_response=not_html,
            checksum_matches_manifest=checksum_match,
        ),
        size_bytes,
        sha256,
    )


def verify_opencv_load(spec: ModelSpec, path: Path) -> tuple[str, str | None]:
    try:
        import cv2
    except Exception as exc:
        return "error", f"OpenCV import failed: {exc}"

    try:
        if spec.key == "yunet":
            if not hasattr(cv2, "FaceDetectorYN"):
                return "error", f"cv2.FaceDetectorYN unavailable in OpenCV {cv2.__version__}"
            detector = cv2.FaceDetectorYN.create(
                model=str(path),
                config="",
                input_size=(320, 320),
                score_threshold=0.9,
                nms_threshold=0.3,
                top_k=5000,
                backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                target_id=cv2.dnn.DNN_TARGET_CPU,
            )
            if detector is None:
                return "error", "cv2.FaceDetectorYN.create returned None"
            return "loaded", None

        if spec.key == "sface":
            if not hasattr(cv2, "FaceRecognizerSF"):
                return "error", f"cv2.FaceRecognizerSF unavailable in OpenCV {cv2.__version__}"
            recognizer = cv2.FaceRecognizerSF.create(
                model=str(path),
                config="",
                backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                target_id=cv2.dnn.DNN_TARGET_CPU,
            )
            if recognizer is None:
                return "error", "cv2.FaceRecognizerSF.create returned None"
            return "loaded", None

        if spec.key == "face_landmarker":
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                output_facial_transformation_matrixes=True,
                output_face_blendshapes=False,
            )
            landmarker = FaceLandmarker.create_from_options(options)
            landmarker.close()
            _ = mp.__version__
            return "loaded", None

        return "error", f"Unknown model key: {spec.key}"
    except Exception as exc:
        logger.warning("Failed to load model %s with OpenCV: %s", spec.key, exc)
        return "error", str(exc)


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {}
    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def verify_model_spec(
    spec: ModelSpec,
    models_dir: Path,
    project_root: Path,
    manifest: dict[str, Any],
    *,
    loaded_keys: set[str] | None = None,
) -> ModelStatusItem:
    model_path = models_dir / spec.filename
    manifest_entry = (manifest.get("models") or {}).get(spec.key) if isinstance(manifest, dict) else None
    expected_sha256 = manifest_entry.get("sha256") if isinstance(manifest_entry, dict) else None

    integrity, size_bytes, sha256 = inspect_model_file(
        model_path,
        min_expected_bytes=spec.min_expected_bytes,
        expected_sha256=expected_sha256,
    )

    if not integrity.exists:
        load_status = "missing"
        error = f"Model file not found at models/{spec.filename}. Run scripts/download_models.py."
    elif not (integrity.not_lfs_pointer and integrity.not_html_response and integrity.is_binary_size_valid):
        load_status = "invalid"
        error = "Model file failed binary integrity verification (invalid size, HTML, or Git LFS pointer)."
    elif integrity.checksum_matches_manifest is False:
        load_status = "invalid"
        error = "Model SHA-256 checksum does not match models/manifest.json."
    elif loaded_keys and spec.key in loaded_keys:
        # Already verified and resident inside the active singleton VisionPipeline.
        load_status, error = "loaded", None
    else:
        load_status, error = verify_opencv_load(spec, model_path)

    relative_path = model_path.relative_to(project_root).as_posix()
    ready = (
        integrity.exists
        and integrity.is_binary_size_valid
        and integrity.not_lfs_pointer
        and integrity.not_html_response
        and integrity.checksum_matches_manifest is not False
        and load_status == "loaded"
    )

    return ModelStatusItem(
        key=spec.key,
        display_name=spec.display_name,
        role=spec.role,
        filename=spec.filename,
        relative_path=relative_path,
        source_url=spec.source_url,
        source_repo=spec.source_repo,
        license=spec.license,
        min_expected_bytes=spec.min_expected_bytes,
        file_size_bytes=size_bytes,
        sha256=sha256,
        integrity=integrity,
        opencv_load_status=load_status,  # type: ignore[arg-type]
        opencv_error=error,
        ready=ready,
    )
