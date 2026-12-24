"""SFace embedding extraction, vector validation, L2 normalization, and similarity math."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.vision.detector import DetectedFace


class InvalidEmbeddingError(ValueError):
    """Raised when an embedding vector is malformed, non-finite, or zero-length."""


@dataclass(frozen=True)
class EmbeddingResult:
    vector: np.ndarray  # 1-D float32, L2-normalized (||v|| == 1.0)
    raw_norm: float
    l2_norm: float
    dim: int
    model_name: str
    model_version: str

    def to_bytes(self) -> bytes:
        return self.vector.astype(np.float32, copy=False).tobytes()


def validate_and_normalize(vec: np.ndarray, expected_dim: int = 128) -> tuple[np.ndarray, float, float]:
    """Validate finite, non-zero embedding and return L2-normalized float32 vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != expected_dim:
        raise InvalidEmbeddingError(f"Expected {expected_dim}-D embedding, got {arr.size}-D")
    if not np.all(np.isfinite(arr)):
        raise InvalidEmbeddingError("Embedding contains NaN or infinite values")
    raw_norm = float(np.linalg.norm(arr))
    if raw_norm <= 1e-8 or not np.isfinite(raw_norm):
        raise InvalidEmbeddingError("Embedding vector has zero or degenerate norm")
    normalized = (arr / raw_norm).astype(np.float32)
    final_norm = float(np.linalg.norm(normalized))
    if abs(final_norm - 1.0) > 1e-3:
        raise InvalidEmbeddingError("Embedding L2 normalization failed")
    return normalized, raw_norm, final_norm


def embedding_from_bytes(blob: bytes, expected_dim: int = 128) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32)
    normalized, _, _ = validate_and_normalize(arr, expected_dim=expected_dim)
    return normalized


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray, expected_dim: int = 128) -> float:
    """Compute validated cosine similarity in [-1, 1]. Not a probability."""
    a, _, _ = validate_and_normalize(vec_a, expected_dim=expected_dim)
    b, _, _ = validate_and_normalize(vec_b, expected_dim=expected_dim)
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray, expected_dim: int = 128) -> float:
    """Compute validated Euclidean (L2) distance between normalized embeddings."""
    a, _, _ = validate_and_normalize(vec_a, expected_dim=expected_dim)
    b, _, _ = validate_and_normalize(vec_b, expected_dim=expected_dim)
    return float(np.linalg.norm(a - b))


def compute_representative_embedding(embeddings: list[np.ndarray], expected_dim: int = 128) -> np.ndarray:
    """Validate all input vectors, average them, and L2 re-normalize."""
    if not embeddings:
        raise InvalidEmbeddingError("Cannot compute representative embedding from empty list")
    validated = [validate_and_normalize(v, expected_dim=expected_dim)[0] for v in embeddings]
    mean_vec = np.mean(np.stack(validated, axis=0), axis=0).astype(np.float32)
    representative, _, _ = validate_and_normalize(mean_vec, expected_dim=expected_dim)
    return representative


class SFaceEmbedder:
    """Thread-safe OpenCV SFace alignCrop + feature extraction engine."""

    def __init__(
        self,
        model_path: Path,
        model_name: str = "sface",
        model_version: str = "2021dec",
        expected_dim: int = 128,
    ) -> None:
        self._model_path = model_path
        self._model_name = model_name
        self._model_version = model_version
        self._expected_dim = expected_dim
        self._lock = threading.Lock()
        self._recognizer = cv2.FaceRecognizerSF.create(
            model=str(model_path),
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def extract(self, frame_bgr: np.ndarray, face: DetectedFace) -> EmbeddingResult:
        with self._lock:
            aligned = self._recognizer.alignCrop(frame_bgr, face.raw_row)
            if aligned is None or aligned.size == 0:
                raise InvalidEmbeddingError("SFace alignCrop returned an empty crop")
            raw_feat = self._recognizer.feature(aligned)

        normalized, raw_norm, final_norm = validate_and_normalize(
            raw_feat, expected_dim=self._expected_dim
        )
        return EmbeddingResult(
            vector=normalized,
            raw_norm=raw_norm,
            l2_norm=final_norm,
            dim=self._expected_dim,
            model_name=self._model_name,
            model_version=self._model_version,
        )
