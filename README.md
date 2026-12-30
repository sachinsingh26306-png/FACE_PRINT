# Faceprint — Facial Recognition & Intelligence Platform (`v1.0.0`)

A local-first, CPU-friendly facial recognition, guided enrollment, similarity analysis, and data science platform built as a Foundation of Data Science academic project.

All webcam capture, computer vision inference, biometric storage, and machine learning experiments run strictly on `127.0.0.1` — zero cloud services, zero paid APIs, and zero external biometric data transmission.

---

## Features

- **Guided Facial Enrollment (`/scanner`)**: Consent-gated smartphone-style oval capture guiding 5 head poses (`front`, `left`, `right`, `up`, `down`), automatic neutral calibration, quality & redundancy filtering, 24 accepted samples per session, zero raw photos saved permanently.
- **Live Facial Recognition (`/recognition`)**: Binary WebSocket frame streaming, real-time face detection, temporal match stabilization, unknown/ambiguous/multi-face rejection, and provisional threshold disclosure.
- **1:1 Face Comparison (`/compare`)**: Compare two uploaded photos, two webcam captures, or two enrolled profiles strictly in memory.
- **Face Universe (`/universe`)**: Interactive 2D/3D PCA embedding explorer (`InstancedMesh` in Three.js/R3F + SVG 2D fallback) with 7 color modes (`Identity`, `K-Means`, `DBSCAN`, `Hierarchical`, `Head pose`, `Quality`, `Session`), filters, projected centroids, real 128-D nearest-neighbour inspection, fullscreen, and an educational viva guide.
- **Insights (`/analytics`)**: Minimal tabbed data science workspace with lazy-loaded Plotly charts covering EDA, data quality, Pearson/Spearman correlations, PCA variance, clustering comparisons, session-separated classification, cross-session ROC/EER verification, and similarity matrices.
- **Settings & Privacy (`/settings`)**: Light / Dark / System themes, camera discovery, participant management (rename, multi-session enrollment, cascading deletion), local-only privacy statement, and expandable diagnostics.
- **Database Reliability**: Stored at `%LOCALAPPDATA%\FACEPRINT\faceprint.db` (outside OneDrive and Git) with `PRAGMA foreign_keys=ON`, `journal_mode=DELETE`, `synchronous=FULL`, `busy_timeout=5000`, integrity checks, and SQLite Backup API backup/restore endpoints.

## Screenshots

*Screenshots are omitted from version control until captured manually from a local desktop browser.*

## Technology Stack

- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4, Motion for React, Lucide React, React Router, Three.js, React Three Fiber, Plotly (`plotly.js-dist-min`), Inter (`@fontsource/inter`).
- **Backend**: Python, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0, SQLite, WebSockets.
- **Computer Vision (Pretrained, CPU)**: OpenCV (`opencv-contrib-python`), YuNet (`face_detection_yunet_2023mar.onnx`), SFace (`face_recognition_sface_2021dec.onnx`), MediaPipe Face Landmarker (`face_landmarker.task`).
- **Data Science & ML**: NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, Seaborn, Jupyter (`notebooks/faceprint_data_science.ipynb`).

## Architecture

```text
Browser (http://127.0.0.1:8000 in release mode | :5173 in dev mode)
  └── React 19 + TypeScript + Tailwind v4 + Three.js/R3F + Plotly
        │  REST /api/* & Origin-Validated Binary WebSockets /api/ws/*
        ▼
FastAPI Server (127.0.0.1:8000)
  ├── vision/       YuNet, SFace, MediaPipe Landmarker, quality & enrollment state machine
  ├── analytics/    dataset, EDA, features, PCA, clustering, classification, verification, universe
  ├── database/     SQLAlchemy 2.0 + SQLite (integrity checks & backup API)
  ├── services/     system diagnostics, model verifier, participant persistence
  └── frontend/dist Static SPA serving in release mode
        │
        ├── %LOCALAPPDATA%\FACEPRINT\faceprint.db       (outside OneDrive, gitignored)
        ├── %LOCALAPPDATA%\FACEPRINT\backups\*.db       (SQLite backups, outside OneDrive)
        └── models\*.onnx, *.task                       (fetched via scripts/download_models.py)
```

## Quick Start (Windows)

### First-Time Setup
```bat
scripts\setup.bat
```
Creates `backend\.venv`, installs Python and frontend dependencies, downloads and verifies pretrained models from official sources, and builds the frontend.

### Launch Application (Release Mode)
Double-click **`Faceprint.bat`** in the project root.

It verifies the environment, starts the local backend serving the production frontend on `http://127.0.0.1:8000/`, waits for `/api/health`, and opens your default browser automatically.

### Stop Application
```bat
scripts\stop.bat
```

### Development Mode (Hot Reload)
Run backend and frontend dev servers separately with `scripts\start.bat`, then open `http://127.0.0.1:5173/`.

## Machine Learning Methodology

- **Pretrained Inference (Not Trained From Scratch)**: YuNet (face detection), MediaPipe Face Landmarker (478 landmarks & head pose), and SFace (128-D L2-normalized embeddings).
- **Project-Trained Experimental Models**: Cosine Centroid Baseline, K-Nearest Neighbours, Logistic Regression, Linear SVM, Random Forest, K-Means, DBSCAN, Agglomerative Hierarchical clustering, and PCA dimensionality reduction.
- **Data Leakage Prevention**: Entire enrollment sessions are separated across train, validation, and test splits; adjacent frames from the same session are never split across sets; scalers and centroids fit strictly on training data.
- **Participant-Level Eligibility**: Participants with fewer than 2 independent sessions are cleanly excluded from cross-session evaluation and disclosed explicitly. Two-session exploratory evaluation is clearly distinguished from independent three-session calibration and testing.

## Privacy Considerations & Limitations

- Explicit informed consent is enforced before enrollment.
- Raw webcam frames and comparison photos are processed in memory and **not** permanently stored by default.
- Raw 128-D embedding vectors and participant names are excluded from analytics responses and application logs.
- Deleting a participant cascades to all associated sessions and embeddings and invalidates cached analytics. Note: previously saved local backup files inside `%LOCALAPPDATA%\FACEPRINT\backups\` retain snapshots from when they were created until deleted manually.
- **Prototype Notice**: Faceprint is an **educational facial analysis prototype**. It does not provide security-grade authentication, demographic generalization guarantees, or spoof/liveness resistance. Cosine similarity is a geometric vector metric, **not** a probability or verified accuracy percentage.

## Documentation

- [Project Report](docs/project-report.md)
- [User Guide](docs/user-guide.md)
- [Architecture](docs/architecture.md)
- [Database Schema](docs/database-schema.md)
- [Data Science Methodology](docs/data-science-methodology.md)
- [Machine Learning Experiments](docs/machine-learning-experiments.md)
- [Model Evaluation](docs/model-evaluation.md)
- [Mathematical Foundations](docs/mathematical-foundations.md)
- [Model Sources & Licenses](docs/model-sources.md)
- [Viva Questions (35 Q&As)](docs/viva-questions.md)
- [Changelog](CHANGELOG.md)

## Model Acknowledgements

- **YuNet** (`face_detection_yunet_2023mar.onnx`) — OpenCV Zoo (`opencv/opencv_zoo`, MIT License)
- **SFace** (`face_recognition_sface_2021dec.onnx`) — OpenCV Zoo (`opencv/opencv_zoo`, Apache-2.0 License)
- **MediaPipe Face Landmarker** (`face_landmarker.task`) — Google AI Edge (`google-ai-edge/mediapipe`, Apache-2.0 License)

## Author

**Sachin Kumar Singh**  
LinkedIn: https://www.linkedin.com/in/sachin-kumar-singh-037042366/
