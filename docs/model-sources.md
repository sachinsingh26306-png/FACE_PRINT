# Pretrained Model Sources

FACEPRINT uses official pretrained ONNX models from the **OpenCV Zoo** (`opencv/opencv_zoo`). No facial recognition models are trained from scratch.

| Model | Filename | Role | Repository | License |
| --- | --- | --- | --- | --- |
| **YuNet** | `face_detection_yunet_2023mar.onnx` | Face detection & 5-point landmark localization | `opencv/opencv_zoo` | MIT |
| **SFace** | `face_recognition_sface_2021dec.onnx` | Aligned face feature extraction (128-D embedding) | `opencv/opencv_zoo` | Apache-2.0 |
| **MediaPipe Face Landmarker** | `face_landmarker.task` | 478-point facial landmarks & 4×4 head pose matrix | `google-ai-edge/mediapipe` | Apache-2.0 |

## Reproducible Download & Verification

Run:

```bat
backend\.venv\Scripts\python.exe scripts\download_models.py
```

The script fetches weights from the official OpenCV Zoo GitHub raw endpoint (falling back to the official `opencv/opencv_zoo` Hugging Face mirror if GitHub redirects or rate-limits), checks that each file is a genuine binary ONNX model (rejects Git LFS pointers, HTML/XML responses, and truncated downloads), verifies CPU loading via `cv2.FaceDetectorYN.create` and `cv2.FaceRecognizerSF.create`, and records exact file size, SHA-256 checksum, source URL, and load status in `models/manifest.json`.
