"""Frame and facial ROI quality assessment with instruction hysteresis smoothing."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.vision.config import DEFAULT_VISION_CONFIG, DetectionThresholds, QualityThresholds
from app.vision.detector import DetectedFace


@dataclass(frozen=True)
class QualityReport:
    brightness: float
    contrast: float
    sharpness: float
    blur_score: float  # normalized [0..1], higher = sharper
    face_ratio: float
    center_offset_x: float
    center_offset_y: float
    detection_confidence: float
    is_cropped: bool
    overall_score: float  # [0..1]
    accepted: bool
    issues: tuple[str, ...]
    primary_message: str | None

    def to_meta_dict(self) -> dict:
        return {
            "brightness": round(self.brightness, 1),
            "contrast": round(self.contrast, 1),
            "sharpness": round(self.sharpness, 1),
            "blur_score": round(self.blur_score, 3),
            "face_ratio": round(self.face_ratio, 3),
            "center_offset_x": round(self.center_offset_x, 3),
            "center_offset_y": round(self.center_offset_y, 3),
            "detection_confidence": round(self.detection_confidence, 3),
            "is_cropped": self.is_cropped,
            "overall_score": round(self.overall_score, 3),
        }

    def to_public_dict(self) -> dict:
        return {
            **self.to_meta_dict(),
            "accepted": self.accepted,
            "issues": list(self.issues),
            "primary_message": self.primary_message,
        }


class InstructionSmoother:
    """Prevents rapid flickering of live user guidance text."""

    def __init__(self, hold_sec: float = DEFAULT_VISION_CONFIG.instruction_hold_sec) -> None:
        self._hold_sec = hold_sec
        self._current_message: str = "Center your face"
        self._last_change: float = 0.0

    def reset(self, message: str = "Center your face") -> None:
        self._current_message = message
        self._last_change = time.monotonic()

    def update(self, candidate: str, *, urgent: bool = False) -> str:
        now = time.monotonic()
        if candidate == self._current_message:
            return candidate
        if urgent or (now - self._last_change) >= self._hold_sec:
            self._current_message = candidate
            self._last_change = now
        return self._current_message


def assess_face_quality(
    frame_bgr: np.ndarray,
    face: DetectedFace,
    *,
    det_thresholds: DetectionThresholds = DEFAULT_VISION_CONFIG.detection,
    qual_thresholds: QualityThresholds = DEFAULT_VISION_CONFIG.quality,
    require_centering: bool = True,
) -> QualityReport:
    """Evaluate real visual quality metrics for a detected face ROI."""
    h, w = frame_bgr.shape[:2]
    x0 = max(0, int(face.x))
    y0 = max(0, int(face.y))
    x1 = min(w, int(face.x + face.width))
    y1 = min(h, int(face.y + face.height))

    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 16 or roi.shape[1] < 16:
        return QualityReport(
            brightness=0.0,
            contrast=0.0,
            sharpness=0.0,
            blur_score=0.0,
            face_ratio=face.height_ratio,
            center_offset_x=face.center_offset_x,
            center_offset_y=face.center_offset_y,
            detection_confidence=face.confidence,
            is_cropped=True,
            overall_score=0.0,
            accepted=False,
            issues=("face_too_small",),
            primary_message="Move slightly closer",
        )

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    # Normalize ROI resolution before Laplacian variance so sharpness is comparable across distances
    resized = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(resized, cv2.CV_64F).var())
    blur_score = float(np.clip(sharpness / 180.0, 0.0, 1.0))

    issues: list[str] = []
    primary: str | None = None

    def flag(code: str, message: str) -> None:
        nonlocal primary
        issues.append(code)
        if primary is None:
            primary = message

    if face.is_cropped:
        flag("face_cropped", "Center your face inside the guide")
    if face.confidence < det_thresholds.min_confidence:
        flag("low_confidence", "Hold still and face the camera")
    if face.height_ratio < det_thresholds.min_face_height_ratio or face.width_ratio < det_thresholds.min_face_width_ratio:
        flag("face_too_small", "Move slightly closer")
    elif face.height_ratio > det_thresholds.max_face_height_ratio:
        flag("face_too_large", "Move slightly further back")

    if require_centering and (
        abs(face.center_offset_x) > qual_thresholds.max_center_offset_x
        or abs(face.center_offset_y) > qual_thresholds.max_center_offset_y
    ):
        flag("off_center", "Center your face")

    if brightness < qual_thresholds.min_brightness:
        flag("too_dark", "Improve the lighting")
    elif brightness > qual_thresholds.max_brightness:
        flag("too_bright", "Reduce glare or harsh lighting")

    if contrast < qual_thresholds.min_contrast:
        flag("low_contrast", "Improve the lighting")

    if sharpness < qual_thresholds.min_sharpness:
        flag("blurry", "Hold still")

    # Weighted quality score [0..1]
    bright_score = 1.0 - min(1.0, abs(brightness - 132.0) / 95.0)
    contrast_score = float(np.clip(contrast / 55.0, 0.0, 1.0))
    size_score = float(np.clip((face.height_ratio - 0.12) / 0.35, 0.0, 1.0))
    conf_score = float(np.clip((face.confidence - 0.5) / 0.45, 0.0, 1.0))
    center_dist = float(np.hypot(face.center_offset_x, face.center_offset_y))
    center_score = float(np.clip(1.0 - center_dist / 0.38, 0.0, 1.0))

    overall = (
        0.26 * blur_score
        + 0.22 * bright_score
        + 0.14 * contrast_score
        + 0.16 * conf_score
        + 0.12 * size_score
        + 0.10 * center_score
    )
    if face.is_cropped:
        overall *= 0.55

    accepted = len(issues) == 0 and overall >= qual_thresholds.min_overall_score

    return QualityReport(
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        blur_score=blur_score,
        face_ratio=face.height_ratio,
        center_offset_x=face.center_offset_x,
        center_offset_y=face.center_offset_y,
        detection_confidence=face.confidence,
        is_cropped=face.is_cropped,
        overall_score=float(np.clip(overall, 0.0, 1.0)),
        accepted=accepted,
        issues=tuple(issues),
        primary_message=primary,
    )
