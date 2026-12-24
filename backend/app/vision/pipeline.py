"""Thread-safe shared CV runtime loading YuNet, SFace, and MediaPipe FaceLandmarker once."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from app.core.config import get_settings
from app.vision.config import DEFAULT_VISION_CONFIG, VisionConfig
from app.vision.detector import DetectedFace, YuNetDetector
from app.vision.embedder import SFaceEmbedder
from app.vision.enrollment import EnrollmentSessionManager
from app.vision.landmarker import FaceLandmarkerEngine
from app.vision.model_registry import MODEL_REGISTRY

logger = logging.getLogger("faceprint.vision.pipeline")


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decode binary JPEG/PNG bytes strictly in memory without writing to disk."""
    if not raw_bytes or len(raw_bytes) < 32:
        return None
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None
    return frame


def resize_for_inference(frame_bgr: np.ndarray, max_width: int = 640, max_height: int = 480) -> np.ndarray:
    """Downscale oversized images while preserving aspect ratio for low CPU latency."""
    h, w = frame_bgr.shape[:2]
    scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
    if scale >= 0.999:
        return frame_bgr
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


class VisionPipeline:
    """Singleton orchestrator for local CPU computer vision engines."""

    def __init__(self, models_dir: Path, config: VisionConfig = DEFAULT_VISION_CONFIG) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._models_dir = models_dir
        self._detector: YuNetDetector | None = None
        self._embedder: SFaceEmbedder | None = None
        self._landmarker: FaceLandmarkerEngine | None = None
        self.sessions = EnrollmentSessionManager(config=config)

    def _model_path(self, key: str) -> Path | None:
        for spec in MODEL_REGISTRY:
            if spec.key == key:
                path = self._models_dir / spec.filename
                return path if path.is_file() else None
        return None

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._detector is None:
                yunet_path = self._model_path("yunet")
                if yunet_path is None:
                    raise RuntimeError("YuNet model file missing. Run scripts/download_models.py.")
                self._detector = YuNetDetector(yunet_path, thresholds=self.config.detection)

            if self._embedder is None:
                sface_path = self._model_path("sface")
                if sface_path is None:
                    raise RuntimeError("SFace model file missing. Run scripts/download_models.py.")
                self._embedder = SFaceEmbedder(
                    sface_path,
                    model_name=self.config.recognition.model_name,
                    model_version=self.config.recognition.model_version,
                    expected_dim=self.config.recognition.embedding_dim,
                )

            if self._landmarker is None:
                mp_path = self._model_path("face_landmarker")
                self._landmarker = FaceLandmarkerEngine(mp_path, pose_thresholds=self.config.pose)

    @property
    def detector(self) -> YuNetDetector:
        self.ensure_loaded()
        assert self._detector is not None
        return self._detector

    @property
    def embedder(self) -> SFaceEmbedder:
        self.ensure_loaded()
        assert self._embedder is not None
        return self._embedder

    @property
    def landmarker(self) -> FaceLandmarkerEngine:
        self.ensure_loaded()
        assert self._landmarker is not None
        return self._landmarker

    def extract_embedding_for_face(self, frame_bgr: np.ndarray, face: DetectedFace):
        return self.embedder.extract(frame_bgr, face)

    def loaded_model_keys(self) -> set[str]:
        with self._lock:
            keys: set[str] = set()
            if self._detector is not None:
                keys.add("yunet")
            if self._embedder is not None:
                keys.add("sface")
            if self._landmarker is not None:
                keys.add("face_landmarker")
            return keys

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
            self._detector = None
            self._embedder = None


_pipeline: VisionPipeline | None = None
_pipeline_lock = threading.Lock()


def get_loaded_model_keys() -> set[str]:
    """Return model keys already initialized in the singleton pipeline without loading."""
    with _pipeline_lock:
        if _pipeline is None:
            return set()
        return _pipeline.loaded_model_keys()


def get_vision_pipeline() -> VisionPipeline:
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            settings = get_settings()
            _pipeline = VisionPipeline(models_dir=settings.models_dir)
        return _pipeline


def close_vision_pipeline() -> None:
    global _pipeline
    with _pipeline_lock:
        if _pipeline is not None:
            _pipeline.close()
            _pipeline = None
