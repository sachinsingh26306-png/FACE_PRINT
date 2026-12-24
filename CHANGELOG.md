# Changelog

## [1.0.0] — 2026-12-21

### Added
- **Foundation & Design System**: FastAPI + SQLAlchemy + SQLite backend, reproducible OpenCV Zoo & MediaPipe model verifier (`scripts/download_models.py`), React 19 + TypeScript + Tailwind v4 consumer interface with Light, Dark, and System themes and bundled Inter typography.
- **Computer Vision & Guided Enrollment**: YuNet face detection, MediaPipe 1.5.0 Face Landmarker (478 landmarks & 4×4 matrix head pose with YuNet 5-point fallback), SFace 128-D L2-normalized embeddings, quality control with instruction smoothing, 15-state guided enrollment workflow (`/scanner`), live recognition (`/recognition`), stateless 1:1 comparison (`/compare`), and multi-session participant management.
- **Data Science & ML Pipeline**: Read-only pseudonymized dataset extraction, EDA, Pearson/Spearman correlations, descriptive feature engineering, PCA (2D/3D), K-Means, DBSCAN, Agglomerative Hierarchical clustering, session-aware classification experiments, cross-session ROC/FAR/FRR/EER verification, cosine similarity recommendation engine, tabbed `Insights` workspace (`/analytics`), and 25-cell executable Jupyter notebook (`notebooks/faceprint_data_science.ipynb`).
- **Face Universe**: Interactive 2D/3D PCA explorer (`/universe`) using instanced Three.js/R3F spheres with SVG 2D fallback, 7 visualization modes, filters, projected centroids, real 128-D nearest-neighbour inspection, fullscreen, and educational modal.
- **Release Hardening & Windows UX**:
  - Cross-session participant eligibility fix (mixed distributions like `[2, 1, 3]` include eligible participants while disclosing excluded ones; distinguishes two-session exploratory from three-session independent evaluation).
  - SQLite reliability (`journal_mode=DELETE`, `synchronous=FULL`, `busy_timeout=5000`), integrity check API, automatic startup backup, and confirmed restore endpoints under `%LOCALAPPDATA%\FACEPRINT\backups\`.
  - Origin validation on WebSocket endpoints (`/api/ws/*`).
  - Production SPA static serving via FastAPI + root-level `Faceprint.bat` launcher.
  - Upgraded `LogisticRegression` parameter from deprecated `C` to `alpha` (`scikit-learn 1.10+`).
  - Academic project report, user guide, and 35 viva questions.
