"""Guided facial enrollment state machine and in-memory session manager.

No samples are persisted until the session reaches VALIDATING -> SAVING and passes
all pose coverage, sample count, and embedding validation checks. Cancelling
immediately discards all buffered biometric vectors.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np

from app.vision.config import DEFAULT_VISION_CONFIG, VisionConfig
from app.vision.embedder import (
    EmbeddingResult,
    InvalidEmbeddingError,
    compute_representative_embedding,
    cosine_similarity,
)
from app.vision.landmarker import HeadPose, PoseSmoother
from app.vision.quality import InstructionSmoother, QualityReport


class EnrollmentState(str, Enum):
    IDLE = "IDLE"
    CONSENT_REQUIRED = "CONSENT_REQUIRED"
    CAMERA_INITIALIZING = "CAMERA_INITIALIZING"
    FACE_POSITIONING = "FACE_POSITIONING"
    CALIBRATING = "CALIBRATING"
    CAPTURING_FRONT = "CAPTURING_FRONT"
    CAPTURING_LEFT = "CAPTURING_LEFT"
    CAPTURING_RIGHT = "CAPTURING_RIGHT"
    CAPTURING_UP = "CAPTURING_UP"
    CAPTURING_DOWN = "CAPTURING_DOWN"
    VALIDATING = "VALIDATING"
    SAVING = "SAVING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


POSE_ORDER: tuple[str, ...] = ("front", "left", "right", "up", "down")

POSE_TO_STATE: dict[str, EnrollmentState] = {
    "front": EnrollmentState.CAPTURING_FRONT,
    "left": EnrollmentState.CAPTURING_LEFT,
    "right": EnrollmentState.CAPTURING_RIGHT,
    "up": EnrollmentState.CAPTURING_UP,
    "down": EnrollmentState.CAPTURING_DOWN,
}

POSE_INSTRUCTIONS: dict[str, str] = {
    "front": "Look straight",
    "left": "Slowly turn left",
    "right": "Slowly turn right",
    "up": "Look slightly upward",
    "down": "Look slightly downward",
}


@dataclass(frozen=True)
class AcceptedSample:
    pose_category: str
    embedding: np.ndarray
    raw_norm: float
    l2_norm: float
    dim: int
    model_name: str
    model_version: str
    quality_score: float
    quality_meta: dict
    detection_score: float
    bbox_dict: dict
    pose_dict: dict | None
    captured_at: datetime


@dataclass
class EnrollmentSessionState:
    session_id: str
    display_name: str
    participant_id: str | None
    consent_given: bool
    consent_notes: str | None
    config: VisionConfig = DEFAULT_VISION_CONFIG
    state: EnrollmentState = EnrollmentState.FACE_POSITIONING
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    calibration_samples: list[HeadPose] = field(default_factory=list)
    calibration_pose: HeadPose | None = None
    samples: list[AcceptedSample] = field(default_factory=list)
    pose_counts: dict[str, int] = field(
        default_factory=lambda: {pose: 0 for pose in POSE_ORDER}
    )
    rejected_count: int = 0
    last_accepted_at: float = 0.0
    last_sample_by_pose: dict[str, np.ndarray] = field(default_factory=dict)
    landmark_backend: str = "mediapipe"
    error_message: str | None = None
    pose_smoother: PoseSmoother = field(default_factory=PoseSmoother)
    instruction_smoother: InstructionSmoother = field(default_factory=InstructionSmoother)
    current_pose_index: int = 0

    @property
    def targets(self) -> dict[str, int]:
        return self.config.enrollment.as_dict()

    @property
    def total_target(self) -> int:
        return self.config.enrollment.total

    @property
    def accepted_count(self) -> int:
        return len(self.samples)

    @property
    def active_pose(self) -> str | None:
        if self.current_pose_index < len(POSE_ORDER):
            return POSE_ORDER[self.current_pose_index]
        return None

    def is_ready_to_save(self) -> bool:
        targets = self.targets
        return (
            self.state in (EnrollmentState.VALIDATING, EnrollmentState.SAVING)
            and all(self.pose_counts[p] >= targets[p] for p in POSE_ORDER)
            and self.accepted_count >= self.total_target
        )

    def reset_capture(self) -> None:
        self.calibration_samples.clear()
        self.calibration_pose = None
        self.samples.clear()
        self.pose_counts = {pose: 0 for pose in POSE_ORDER}
        self.rejected_count = 0
        self.last_accepted_at = 0.0
        self.last_sample_by_pose.clear()
        self.current_pose_index = 0
        self.error_message = None
        self.pose_smoother.reset()
        self.instruction_smoother.reset("Center your face")
        self.state = EnrollmentState.FACE_POSITIONING

    def wipe_biometrics(self) -> None:
        self.samples.clear()
        self.last_sample_by_pose.clear()
        self.calibration_samples.clear()
        self.pose_counts = {pose: 0 for pose in POSE_ORDER}
        self.current_pose_index = 0

    def relative_pose(self, smoothed: HeadPose) -> tuple[float, float, float]:
        if self.calibration_pose is None:
            return smoothed.yaw, smoothed.pitch, smoothed.roll
        return (
            smoothed.yaw - self.calibration_pose.yaw,
            smoothed.pitch - self.calibration_pose.pitch,
            smoothed.roll - self.calibration_pose.roll,
        )

    def evaluate_pose_match(self, target_pose: str, dyaw: float, dpitch: float, droll: float) -> tuple[bool, str | None]:
        pt = self.config.pose
        # Sign convention verified against MediaPipe 4x4 matrix on raw unmirrored camera frame:
        # User turning LEFT in mirrored preview shifts nose toward image RIGHT -> NEGATIVE dyaw.
        # User turning RIGHT in mirrored preview shifts nose toward image LEFT -> POSITIVE dyaw.
        # User looking UP -> NEGATIVE dpitch; looking DOWN -> POSITIVE dpitch.
        if target_pose == "front":
            if abs(dyaw) <= pt.front_max_yaw and abs(dpitch) <= pt.front_max_pitch and abs(droll) <= pt.front_max_roll:
                return True, None
            return False, "Look straight"

        if target_pose == "left":
            if -pt.turn_max_yaw <= dyaw <= -pt.turn_min_yaw:
                return True, None
            if dyaw < -pt.turn_max_yaw:
                return False, "Turn slightly back toward center"
            return False, "Turn slightly further left"

        if target_pose == "right":
            if pt.turn_min_yaw <= dyaw <= pt.turn_max_yaw:
                return True, None
            if dyaw > pt.turn_max_yaw:
                return False, "Turn slightly back toward center"
            return False, "Turn slightly further right"

        if target_pose == "up":
            if -pt.tilt_max_pitch <= dpitch <= -pt.tilt_min_pitch:
                return True, None
            if dpitch < -pt.tilt_max_pitch:
                return False, "Lower your chin slightly"
            return False, "Look slightly further upward"

        if target_pose == "down":
            if pt.tilt_min_pitch <= dpitch <= pt.tilt_max_pitch:
                return True, None
            if dpitch > pt.tilt_max_pitch:
                return False, "Raise your chin slightly"
            return False, "Look slightly further downward"

        return False, "Look straight"

    def progress_payload(self) -> dict:
        targets = self.targets
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "active_pose": self.active_pose,
            "pose_counts": dict(self.pose_counts),
            "pose_targets": targets,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "total_target": self.total_target,
            "progress_ratio": round(
                min(1.0, self.accepted_count / max(1, self.total_target)), 4
            ),
            "calibrated": self.calibration_pose is not None,
            "landmark_backend": self.landmark_backend,
            "ready_to_save": self.is_ready_to_save(),
        }

    def process_frame_observation(
        self,
        *,
        face_count: int,
        quality: QualityReport | None,
        raw_pose: HeadPose | None,
        landmark_backend: str,
        bbox_dict: dict | None,
        embedding_supplier,  # callable returning EmbeddingResult (invoked lazily only on valid candidates!)
    ) -> dict:
        """Advance enrollment state machine ONLY on real accepted samples."""
        self.landmark_backend = landmark_backend

        if self.state in (EnrollmentState.COMPLETED, EnrollmentState.CANCELLED, EnrollmentState.ERROR):
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": "Enrollment finished" if self.state == EnrollmentState.COMPLETED else "Enrollment inactive",
                "quality": None,
                "pose": None,
            }

        if self.state in (EnrollmentState.VALIDATING, EnrollmentState.SAVING):
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": "Validating samples",
                "quality": quality.to_public_dict() if quality else None,
                "pose": None,
            }

        if face_count == 0:
            self.rejected_count += 1
            msg = self.instruction_smoother.update("Center your face", urgent=True)
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": msg,
                "quality": None,
                "pose": None,
            }

        if face_count > 1:
            self.rejected_count += 1
            msg = self.instruction_smoother.update("Only one face should be visible", urgent=True)
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": msg,
                "quality": None,
                "pose": None,
            }

        if quality is None or raw_pose is None:
            self.rejected_count += 1
            msg = self.instruction_smoother.update("Hold still")
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": msg,
                "quality": quality.to_public_dict() if quality else None,
                "pose": None,
            }

        smoothed_pose = self.pose_smoother.update(raw_pose)
        dyaw, dpitch, droll = self.relative_pose(smoothed_pose)
        pose_payload = {
            "raw": smoothed_pose.to_dict(),
            "relative": {
                "yaw": round(dyaw, 1),
                "pitch": round(dpitch, 1),
                "roll": round(droll, 1),
            },
        }

        if not quality.accepted:
            self.rejected_count += 1
            hint = quality.primary_message or "Hold still"
            msg = self.instruction_smoother.update(hint, urgent=("cropped" in quality.issues or "face_too_small" in quality.issues))
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": msg,
                "quality": quality.to_public_dict(),
                "pose": pose_payload,
            }

        # State: FACE_POSITIONING -> CALIBRATING
        if self.state == EnrollmentState.FACE_POSITIONING:
            self.state = EnrollmentState.CALIBRATING
            self.calibration_samples.clear()

        # State: CALIBRATING (capture neutral frontal baseline)
        if self.state == EnrollmentState.CALIBRATING:
            pt = self.config.pose
            if (
                abs(smoothed_pose.yaw) <= pt.neutral_max_yaw + 14.0
                and abs(smoothed_pose.pitch) <= pt.neutral_max_pitch + 14.0
                and abs(smoothed_pose.roll) <= pt.neutral_max_roll
            ):
                self.calibration_samples.append(smoothed_pose)
                if len(self.calibration_samples) >= pt.calibration_frames_required:
                    avg_yaw = float(np.mean([p.yaw for p in self.calibration_samples]))
                    avg_pitch = float(np.mean([p.pitch for p in self.calibration_samples]))
                    avg_roll = float(np.mean([p.roll for p in self.calibration_samples]))
                    self.calibration_pose = HeadPose(
                        yaw=avg_yaw, pitch=avg_pitch, roll=avg_roll, source=smoothed_pose.source
                    )
                    self.state = EnrollmentState.CAPTURING_FRONT
                    self.instruction_smoother.reset(POSE_INSTRUCTIONS["front"])
                    return {
                        **self.progress_payload(),
                        "sample_accepted": False,
                        "instruction": POSE_INSTRUCTIONS["front"],
                        "quality": quality.to_public_dict(),
                        "pose": pose_payload,
                    }
            msg = self.instruction_smoother.update("Look straight to calibrate")
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": msg,
                "quality": quality.to_public_dict(),
                "pose": pose_payload,
            }

        # Active pose capture states
        target_pose = self.active_pose
        if target_pose is None:
            self.state = EnrollmentState.VALIDATING
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": "Validating samples",
                "quality": quality.to_public_dict(),
                "pose": pose_payload,
            }

        self.state = POSE_TO_STATE[target_pose]
        pose_ok, pose_hint = self.evaluate_pose_match(target_pose, dyaw, dpitch, droll)
        if not pose_ok:
            msg = self.instruction_smoother.update(pose_hint or POSE_INSTRUCTIONS[target_pose])
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": msg,
                "quality": quality.to_public_dict(),
                "pose": pose_payload,
            }

        now = time.monotonic()
        if (now - self.last_accepted_at) < self.config.quality.min_sample_interval_sec:
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": self.instruction_smoother.update(POSE_INSTRUCTIONS[target_pose]),
                "quality": quality.to_public_dict(),
                "pose": pose_payload,
            }

        # Lazy SFace embedding extraction only when face + quality + pose all pass!
        try:
            emb: EmbeddingResult = embedding_supplier()
        except InvalidEmbeddingError:
            self.rejected_count += 1
            return {
                **self.progress_payload(),
                "sample_accepted": False,
                "instruction": self.instruction_smoother.update("Hold still"),
                "quality": quality.to_public_dict(),
                "pose": pose_payload,
            }

        # Anti-redundancy check: reject near-identical consecutive frame in same pose
        prev_vec = self.last_sample_by_pose.get(target_pose)
        if prev_vec is not None:
            sim = cosine_similarity(prev_vec, emb.vector, expected_dim=emb.dim)
            if sim > self.config.quality.max_redundancy_cosine:
                self.rejected_count += 1
                hint = (
                    "Move slightly for variation"
                    if target_pose == "front"
                    else f"Adjust slightly {target_pose}"
                )
                return {
                    **self.progress_payload(),
                    "sample_accepted": False,
                    "instruction": self.instruction_smoother.update(hint),
                    "quality": quality.to_public_dict(),
                    "pose": pose_payload,
                }

        # Accept sample!
        self.samples.append(
            AcceptedSample(
                pose_category=target_pose,
                embedding=emb.vector,
                raw_norm=emb.raw_norm,
                l2_norm=emb.l2_norm,
                dim=emb.dim,
                model_name=emb.model_name,
                model_version=emb.model_version,
                quality_score=quality.overall_score,
                quality_meta={
                    **quality.to_meta_dict(),
                    "yaw": round(dyaw, 2),
                    "pitch": round(dpitch, 2),
                    "roll": round(droll, 2),
                },
                detection_score=quality.detection_confidence,
                bbox_dict=bbox_dict or {},
                pose_dict={"yaw": round(dyaw, 2), "pitch": round(dpitch, 2), "roll": round(droll, 2)},
                captured_at=datetime.now(timezone.utc),
            )
        )
        self.pose_counts[target_pose] += 1
        self.last_sample_by_pose[target_pose] = emb.vector
        self.last_accepted_at = now

        # Advance pose stage only when actual accepted sample target is met
        if self.pose_counts[target_pose] >= self.targets[target_pose]:
            self.current_pose_index += 1
            if self.current_pose_index < len(POSE_ORDER):
                next_pose = POSE_ORDER[self.current_pose_index]
                self.state = POSE_TO_STATE[next_pose]
                self.instruction_smoother.reset(POSE_INSTRUCTIONS[next_pose])
            else:
                self.state = EnrollmentState.VALIDATING
                self.instruction_smoother.reset("Validating samples")

        return {
            **self.progress_payload(),
            "sample_accepted": True,
            "instruction": (
                POSE_INSTRUCTIONS[self.active_pose]
                if self.active_pose is not None
                else "Return to center · Ready to save"
            ),
            "quality": quality.to_public_dict(),
            "pose": pose_payload,
        }

    def build_validated_bundle(self) -> tuple[np.ndarray, list[AcceptedSample]]:
        """Validate pose coverage and embeddings before atomic DB persistence."""
        if not self.is_ready_to_save():
            raise ValueError("Enrollment session is incomplete; refusing to save.")
        rep = compute_representative_embedding(
            [s.embedding for s in self.samples],
            expected_dim=self.config.recognition.embedding_dim,
        )
        return rep, list(self.samples)


class EnrollmentSessionManager:
    """Thread-safe registry for active in-memory enrollment sessions."""

    def __init__(self, config: VisionConfig = DEFAULT_VISION_CONFIG) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._sessions: dict[str, EnrollmentSessionState] = {}

    def create(
        self,
        *,
        display_name: str,
        participant_id: str | None,
        consent_given: bool,
        consent_notes: str | None = None,
    ) -> EnrollmentSessionState:
        if not consent_given:
            raise ValueError("Explicit biometric processing consent is required before enrollment.")
        cleaned = display_name.strip()
        if not cleaned:
            raise ValueError("Participant display name is required.")

        session_id = str(uuid.uuid4())
        session = EnrollmentSessionState(
            session_id=session_id,
            display_name=cleaned,
            participant_id=participant_id,
            consent_given=True,
            consent_notes=consent_notes.strip() if consent_notes else None,
            config=self._config,
        )
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> EnrollmentSessionState | None:
        with self._lock:
            return self._sessions.get(session_id)

    def cancel(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.state = EnrollmentState.CANCELLED
        session.wipe_biometrics()
        return True

    def remove(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.wipe_biometrics()
