"""MediaPipe 1.5.0 Face Landmarker & head pose engine with YuNet fallback."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.vision.config import DEFAULT_VISION_CONFIG, PoseThresholds
from app.vision.detector import DetectedFace

logger = logging.getLogger("faceprint.vision.landmarker")

# Compact anatomical contour index lists from MediaPipe 478-point topology
# Keeps WebSocket payloads tiny while rendering crisp, expressive face geometry.
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109, 10,
]
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144, 33]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380, 362]
LEFT_BROW_IDX = [70, 63, 105, 66, 107]
RIGHT_BROW_IDX = [336, 296, 334, 293, 300]
NOSE_BRIDGE_IDX = [168, 6, 197, 195, 5, 4]
NOSE_BOTTOM_IDX = [98, 97, 2, 326, 327]
LIPS_OUTER_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61]

CONTOUR_GROUPS: dict[str, list[int]] = {
    "oval": FACE_OVAL_IDX,
    "left_eye": LEFT_EYE_IDX,
    "right_eye": RIGHT_EYE_IDX,
    "left_brow": LEFT_BROW_IDX,
    "right_brow": RIGHT_BROW_IDX,
    "nose_bridge": NOSE_BRIDGE_IDX,
    "nose_bottom": NOSE_BOTTOM_IDX,
    "lips": LIPS_OUTER_IDX,
}


@dataclass(frozen=True)
class HeadPose:
    """Head orientation in degrees in raw camera frame coordinates.

    pitch: positive = looking down, negative = looking up (or calibrated relative).
    yaw: positive = nose pointing toward image LEFT, negative = nose pointing toward image RIGHT.
         (In a mirrored selfie preview, user turning LEFT shifts nose toward image RIGHT -> negative.)
    roll: head tilt clockwise/counter-clockwise.
    """

    yaw: float
    pitch: float
    roll: float
    source: str  # "mediapipe_matrix" | "yunet_fallback"

    def to_dict(self) -> dict:
        return {
            "yaw": round(self.yaw, 2),
            "pitch": round(self.pitch, 2),
            "roll": round(self.roll, 2),
            "source": self.source,
        }


@dataclass(frozen=True)
class LandmarkResult:
    backend: str  # "mediapipe" | "yunet_fallback"
    landmark_count: int
    contours: dict[str, list[list[float]]]
    pose: HeadPose | None
    has_transformation_matrix: bool

    def to_public_dict(self) -> dict:
        return {
            "backend": self.backend,
            "landmark_count": self.landmark_count,
            "contours": self.contours,
            "pose": self.pose.to_dict() if self.pose else None,
            "has_matrix": self.has_transformation_matrix,
        }


class PoseSmoother:
    """Exponential moving average smoother for head pose telemetry."""

    def __init__(self, alpha: float = DEFAULT_VISION_CONFIG.pose.ema_alpha) -> None:
        self._alpha = alpha
        self._prev: tuple[float, float, float] | None = None

    def reset(self) -> None:
        self._prev = None

    def update(self, pose: HeadPose) -> HeadPose:
        if self._prev is None:
            self._prev = (pose.yaw, pose.pitch, pose.roll)
            return pose
        a = self._alpha
        yaw = a * pose.yaw + (1.0 - a) * self._prev[0]
        pitch = a * pose.pitch + (1.0 - a) * self._prev[1]
        roll = a * pose.roll + (1.0 - a) * self._prev[2]
        self._prev = (yaw, pitch, roll)
        return HeadPose(yaw=yaw, pitch=pitch, roll=roll, source=pose.source)


def extract_pose_from_matrix(matrix_4x4: np.ndarray) -> HeadPose:
    """Decompose MediaPipe 4x4 facial transformation matrix into yaw/pitch/roll (degrees)."""
    r = np.asarray(matrix_4x4, dtype=np.float64)[:3, :3]
    # Standard right-handed camera convention: X right, Y up, Z out of screen
    pitch = math.degrees(math.asin(float(np.clip(-r[1, 2], -1.0, 1.0))))
    yaw = math.degrees(math.atan2(float(r[0, 2]), float(r[2, 2])))
    roll = math.degrees(math.atan2(float(r[1, 0]), float(r[1, 1])))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, source="mediapipe_matrix")


def estimate_pose_from_yunet(face: DetectedFace) -> HeadPose:
    """Approximate head pose fallback from YuNet 5-point landmarks."""
    re_x, re_y = face.keypoints_norm[0]
    le_x, le_y = face.keypoints_norm[1]
    nose_x, nose_y = face.keypoints_norm[2]
    rm_x, rm_y = face.keypoints_norm[3]
    lm_x, lm_y = face.keypoints_norm[4]

    eye_mid_x = (re_x + le_x) * 0.5
    eye_mid_y = (re_y + le_y) * 0.5
    mouth_mid_y = (rm_y + lm_y) * 0.5

    inter_eye = max(1e-4, math.hypot(le_x - re_x, le_y - re_y))
    eye_mouth = max(1e-4, mouth_mid_y - eye_mid_y)

    # Yaw: horizontal displacement of nose from eye midpoint relative to inter-eye width.
    # Sign matched to MediaPipe convention: nose left of eye_mid -> positive yaw.
    yaw_ratio = (eye_mid_x - nose_x) / inter_eye
    yaw = float(np.clip(yaw_ratio * 75.0, -55.0, 55.0))

    # Pitch: vertical nose position between eyes and mouth (neutral ~0.48-0.55)
    pitch_ratio = (nose_y - eye_mid_y) / eye_mouth - 0.52
    pitch = float(np.clip(pitch_ratio * 95.0, -40.0, 40.0))

    # Roll: eye line angle
    roll = math.degrees(math.atan2(le_y - re_y, le_x - re_x))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, source="yunet_fallback")


def _yunet_contours(face: DetectedFace) -> dict[str, list[list[float]]]:
    pts = [[round(px, 4), round(py, 4)] for px, py in face.keypoints_norm]
    return {
        "keypoints": pts,
    }


class FaceLandmarkerEngine:
    """Thread-safe MediaPipe Tasks Face Landmarker with clean YuNet fallback."""

    def __init__(
        self,
        model_path: Path | None,
        pose_thresholds: PoseThresholds = DEFAULT_VISION_CONFIG.pose,
    ) -> None:
        self._lock = threading.Lock()
        self._pose_thresholds = pose_thresholds
        self._landmarker = None
        self._mp = None
        self.backend = "yunet_fallback"

        if model_path is not None and model_path.is_file():
            try:
                import mediapipe as mp
                from mediapipe.tasks.python import BaseOptions
                from mediapipe.tasks.python.vision import (
                    FaceLandmarker,
                    FaceLandmarkerOptions,
                    RunningMode,
                )

                options = FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=RunningMode.IMAGE,
                    num_faces=1,
                    output_facial_transformation_matrixes=True,
                    output_face_blendshapes=False,
                )
                self._landmarker = FaceLandmarker.create_from_options(options)
                self._mp = mp
                self.backend = "mediapipe"
                logger.info("MediaPipe FaceLandmarker initialized from %s", model_path.name)
            except Exception as exc:
                logger.warning("MediaPipe FaceLandmarker unavailable, using YuNet fallback: %s", exc)

    def analyze(self, frame_bgr: np.ndarray, primary_face: DetectedFace | None) -> LandmarkResult | None:
        if self._landmarker is not None and self._mp is not None:
            try:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                with self._lock:
                    result = self._landmarker.detect(mp_image)

                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    contours: dict[str, list[list[float]]] = {}
                    for group_name, indices in CONTOUR_GROUPS.items():
                        contours[group_name] = [
                            [round(float(landmarks[idx].x), 4), round(float(landmarks[idx].y), 4)]
                            for idx in indices
                        ]

                    has_matrix = bool(result.facial_transformation_matrixes)
                    pose: HeadPose | None = None
                    if has_matrix:
                        pose = extract_pose_from_matrix(result.facial_transformation_matrixes[0])
                    elif primary_face is not None:
                        pose = estimate_pose_from_yunet(primary_face)

                    return LandmarkResult(
                        backend="mediapipe",
                        landmark_count=len(landmarks),
                        contours=contours,
                        pose=pose,
                        has_transformation_matrix=has_matrix,
                    )
            except Exception as exc:
                logger.debug("MediaPipe inference error, falling back to YuNet keypoints: %s", exc)

        if primary_face is None:
            return None

        return LandmarkResult(
            backend="yunet_fallback",
            landmark_count=len(primary_face.keypoints_norm),
            contours=_yunet_contours(primary_face),
            pose=estimate_pose_from_yunet(primary_face),
            has_transformation_matrix=False,
        )

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
                self._landmarker = None
