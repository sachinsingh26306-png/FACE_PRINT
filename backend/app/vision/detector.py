"""Reusable YuNet face detection wrapper (CPU-first)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.vision.config import DEFAULT_VISION_CONFIG, DetectionThresholds


@dataclass(frozen=True)
class DetectedFace:
    x: float
    y: float
    width: float
    height: float
    confidence: float
    # Normalized bbox [0..1] in raw frame coordinates
    nx: float
    ny: float
    nw: float
    nh: float
    # 5 facial keypoints in normalized [x, y] pairs:
    # right_eye, left_eye, nose_tip, right_mouth, left_mouth
    keypoints_norm: tuple[tuple[float, float], ...]
    raw_row: np.ndarray
    is_cropped: bool
    height_ratio: float
    width_ratio: float
    center_offset_x: float
    center_offset_y: float

    def to_public_dict(self) -> dict:
        return {
            "bbox": {
                "x": round(self.nx, 4),
                "y": round(self.ny, 4),
                "w": round(self.nw, 4),
                "h": round(self.nh, 4),
            },
            "confidence": round(self.confidence, 4),
            "keypoints": [[round(px, 4), round(py, 4)] for px, py in self.keypoints_norm],
            "is_cropped": self.is_cropped,
            "height_ratio": round(self.height_ratio, 4),
            "center_offset": [round(self.center_offset_x, 4), round(self.center_offset_y, 4)],
        }


class YuNetDetector:
    """Thread-safe OpenCV YuNet face detector."""

    def __init__(
        self,
        model_path: Path,
        thresholds: DetectionThresholds = DEFAULT_VISION_CONFIG.detection,
    ) -> None:
        self._model_path = model_path
        self._thresholds = thresholds
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            model=str(model_path),
            config="",
            input_size=(640, 480),
            score_threshold=thresholds.min_confidence,
            nms_threshold=thresholds.nms_threshold,
            top_k=thresholds.top_k,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )
        self._input_size = (640, 480)

    def detect(self, frame_bgr: np.ndarray, *, min_confidence: float | None = None) -> list[DetectedFace]:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return []

        h, w = frame_bgr.shape[:2]
        if w < 16 or h < 16:
            return []

        conf_limit = self._thresholds.min_confidence if min_confidence is None else min_confidence

        with self._lock:
            if self._input_size != (w, h):
                self._detector.setInputSize((w, h))
                self._input_size = (w, h)
            _, raw_faces = self._detector.detect(frame_bgr)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        margin_x = w * self._thresholds.edge_margin_ratio
        margin_y = h * self._thresholds.edge_margin_ratio

        for row in raw_faces:
            score = float(row[14])
            if score < conf_limit:
                continue

            x = float(row[0])
            y = float(row[1])
            fw = float(row[2])
            fh = float(row[3])
            if fw <= 1.0 or fh <= 1.0:
                continue

            is_cropped = (
                x < margin_x
                or y < margin_y
                or (x + fw) > (w - margin_x)
                or (y + fh) > (h - margin_y)
            )

            keypoints = tuple(
                (float(row[4 + i * 2]) / w, float(row[5 + i * 2]) / h)
                for i in range(5)
            )

            cx = (x + fw * 0.5) / w
            cy = (y + fh * 0.5) / h

            results.append(
                DetectedFace(
                    x=x,
                    y=y,
                    width=fw,
                    height=fh,
                    confidence=score,
                    nx=x / w,
                    ny=y / h,
                    nw=fw / w,
                    nh=fh / h,
                    keypoints_norm=keypoints,
                    raw_row=np.array(row, dtype=np.float32, copy=True),
                    is_cropped=is_cropped,
                    height_ratio=fh / h,
                    width_ratio=fw / w,
                    center_offset_x=cx - 0.5,
                    center_offset_y=cy - 0.5,
                )
            )

        # Largest/most prominent face first
        results.sort(key=lambda f: f.width * f.height, reverse=True)
        return results
