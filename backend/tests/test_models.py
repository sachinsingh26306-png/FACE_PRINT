"""Pretrained model integrity and OpenCV Zoo loading tests."""

from __future__ import annotations

from pathlib import Path

from app.core.config import get_settings
from app.vision.model_loader import inspect_model_file, verify_model_spec
from app.vision.model_registry import MODEL_REGISTRY


def test_detects_git_lfs_pointer_as_invalid(tmp_path: Path) -> None:
    fake = tmp_path / "fake.onnx"
    fake.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
        b"size 232589\n"
    )
    integrity, _, _ = inspect_model_file(fake, min_expected_bytes=100, expected_sha256=None)
    assert integrity.exists is True
    assert integrity.not_lfs_pointer is False


def test_detects_html_response_as_invalid(tmp_path: Path) -> None:
    fake = tmp_path / "error.onnx"
    fake.write_bytes(b"<!DOCTYPE html><html><body>404 Not Found</body></html>")
    integrity, _, _ = inspect_model_file(fake, min_expected_bytes=10, expected_sha256=None)
    assert integrity.exists is True
    assert integrity.not_html_response is False


def test_downloaded_models_load_with_opencv() -> None:
    settings = get_settings()
    for spec in MODEL_REGISTRY:
        status = verify_model_spec(spec, settings.models_dir, settings.project_root, manifest={})
        assert status.integrity.exists is True, f"Missing {spec.filename}; run scripts/download_models.py"
        assert status.integrity.not_lfs_pointer is True
        assert status.integrity.not_html_response is True
        assert status.integrity.is_binary_size_valid is True
        assert status.opencv_load_status == "loaded", f"{spec.key} failed to load: {status.opencv_error}"
        assert status.ready is True
