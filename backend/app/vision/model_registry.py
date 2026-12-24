"""Registry of official pretrained models for FACEPRINT."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    role: str
    filename: str
    source_repo: str
    source_url: str
    fallback_url: str
    license: str
    min_expected_bytes: int
    loader: str = "opencv"


MODEL_REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yunet",
        display_name="YuNet Face Detector",
        role="face_detection",
        filename="face_detection_yunet_2023mar.onnx",
        source_repo="opencv/opencv_zoo",
        source_url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        fallback_url=(
            "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        license="MIT",
        min_expected_bytes=150_000,
        loader="opencv",
    ),
    ModelSpec(
        key="sface",
        display_name="SFace Face Recognizer",
        role="face_embedding",
        filename="face_recognition_sface_2021dec.onnx",
        source_repo="opencv/opencv_zoo",
        source_url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        fallback_url=(
            "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        license="Apache-2.0",
        min_expected_bytes=30_000_000,
        loader="opencv",
    ),
    ModelSpec(
        key="face_landmarker",
        display_name="MediaPipe Face Landmarker",
        role="facial_landmarks_and_pose",
        filename="face_landmarker.task",
        source_repo="google-ai-edge/mediapipe",
        source_url=(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task"
        ),
        fallback_url=(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task"
        ),
        license="Apache-2.0",
        min_expected_bytes=2_000_000,
        loader="mediapipe",
    ),
)
