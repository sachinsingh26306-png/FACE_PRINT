# Pretrained Models

Model binary weights (`*.onnx`) are excluded from version control and fetched reproducibly from the official OpenCV Zoo using:

```bat
backend\.venv\Scripts\python.exe scripts\download_models.py
```

The script verifies that each file is a genuine binary ONNX model (not a Git LFS pointer or HTML error page), tests CPU loading through OpenCV, and writes metadata and SHA-256 checksums to `models/manifest.json`.
