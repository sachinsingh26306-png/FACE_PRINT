"""Centralized configurable thresholds for Phase 2 computer vision pipelines.

All recognition and comparison thresholds are PROVISIONAL until independently
evaluated via ROC / FAR / FRR analysis in Phase 3. Cosine similarity is NOT a
probability or verified accuracy percentage.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DetectionThresholds:
    min_confidence: float = 0.65
    nms_threshold: float = 0.30
    top_k: int = 5000
    # Relative to frame min dimension / width
    min_face_height_ratio: float = 0.18
    max_face_height_ratio: float = 0.80
    min_face_width_ratio: float = 0.14
    edge_margin_ratio: float = 0.025


@dataclass(frozen=True)
class QualityThresholds:
    min_brightness: float = 55.0
    max_brightness: float = 215.0
    min_contrast: float = 26.0
    # Laplacian variance on resized 160x160 face ROI
    min_sharpness: float = 42.0
    max_center_offset_x: float = 0.22
    max_center_offset_y: float = 0.22
    min_overall_score: float = 0.48
    # Minimum gap between accepted samples within same pose
    min_sample_interval_sec: float = 0.28
    # Reject near-identical consecutive samples (same pose + very high cosine)
    max_redundancy_cosine: float = 0.985


@dataclass(frozen=True)
class PoseThresholds:
    # Calibration neutrality bounds (degrees)
    calibration_frames_required: int = 3
    neutral_max_yaw: float = 11.0
    neutral_max_pitch: float = 11.0
    neutral_max_roll: float = 14.0

    # Relative to calibrated neutral pose (degrees, mirrored selfie convention)
    front_max_yaw: float = 10.0
    front_max_pitch: float = 10.0
    front_max_roll: float = 14.0

    turn_min_yaw: float = 12.0
    turn_max_yaw: float = 42.0

    tilt_min_pitch: float = 8.0
    tilt_max_pitch: float = 32.0

    # EMA smoothing factor for live head pose telemetry
    ema_alpha: float = 0.38


@dataclass(frozen=True)
class EnrollmentTargets:
    # Total = 24 quality-controlled samples across 5 pose categories
    front: int = 6
    left: int = 5
    right: int = 5
    up: int = 4
    down: int = 4

    def as_dict(self) -> dict[str, int]:
        return {
            "front": self.front,
            "left": self.left,
            "right": self.right,
            "up": self.up,
            "down": self.down,
        }

    @property
    def total(self) -> int:
        return self.front + self.left + self.right + self.up + self.down


@dataclass(frozen=True)
class RecognitionThresholds:
    """Provisional SFace cosine thresholds (OpenCV Zoo reference LFW threshold = 0.363)."""

    match_threshold: float = 0.40
    uncertain_low: float = 0.32
    ambiguous_margin: float = 0.06
    compare_match_threshold: float = 0.38
    compare_uncertain_low: float = 0.30
    # Temporal stabilization across recent live frames
    stabilize_window: int = 4
    stabilize_required: int = 2
    model_name: str = "sface"
    model_version: str = "2021dec"
    embedding_dim: int = 128


@dataclass(frozen=True)
class VisionConfig:
    detection: DetectionThresholds = field(default_factory=DetectionThresholds)
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    pose: PoseThresholds = field(default_factory=PoseThresholds)
    enrollment: EnrollmentTargets = field(default_factory=EnrollmentTargets)
    recognition: RecognitionThresholds = field(default_factory=RecognitionThresholds)
    inference_width: int = 640
    inference_height: int = 480
    # Instruction stability window (minimum seconds before non-critical text swaps)
    instruction_hold_sec: float = 0.45

    def to_public_dict(self) -> dict:
        return {
            "inference_resolution": [self.inference_width, self.inference_height],
            "detection": {
                "min_confidence": self.detection.min_confidence,
                "min_face_height_ratio": self.detection.min_face_height_ratio,
                "max_face_height_ratio": self.detection.max_face_height_ratio,
            },
            "quality": {
                "min_brightness": self.quality.min_brightness,
                "max_brightness": self.quality.max_brightness,
                "min_contrast": self.quality.min_contrast,
                "min_sharpness": self.quality.min_sharpness,
                "max_redundancy_cosine": self.quality.max_redundancy_cosine,
            },
            "pose": {
                "front_max_yaw": self.pose.front_max_yaw,
                "front_max_pitch": self.pose.front_max_pitch,
                "turn_min_yaw": self.pose.turn_min_yaw,
                "turn_max_yaw": self.pose.turn_max_yaw,
                "tilt_min_pitch": self.pose.tilt_min_pitch,
                "tilt_max_pitch": self.pose.tilt_max_pitch,
            },
            "enrollment_targets": self.enrollment.as_dict(),
            "enrollment_total": self.enrollment.total,
            "recognition": {
                "model_name": self.recognition.model_name,
                "model_version": self.recognition.model_version,
                "embedding_dim": self.recognition.embedding_dim,
                "match_threshold": self.recognition.match_threshold,
                "uncertain_low": self.recognition.uncertain_low,
                "ambiguous_margin": self.recognition.ambiguous_margin,
                "compare_match_threshold": self.recognition.compare_match_threshold,
                "compare_uncertain_low": self.recognition.compare_uncertain_low,
                "provisional_notice": (
                    "Thresholds are provisional academic defaults based on the SFace "
                    "OpenCV Zoo reference (0.363). Cosine similarity is not a probability "
                    "or verified accuracy percentage and will be calibrated in Phase 3."
                ),
            },
        }


DEFAULT_VISION_CONFIG = VisionConfig()
