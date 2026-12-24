# Development Roadmap

FACEPRINT is structured into five strictly scoped phases.

## Phase 1 — Foundation and Design System *(Complete)*
- Isolated Python backend environment, FastAPI foundation, SQLite schema foundation, and OpenCV Zoo model verification (YuNet & SFace).
- React + TypeScript + Vite + Tailwind v4 application shell, bundled typography, live diagnostics, and procedural 3D facial geometry overview.
- Reproducible model download script, Windows startup/stop scripts, automated tests, and architectural documentation.

## Phase 2 — Computer Vision and Recognition *(Upcoming)*
- Static image upload and webcam-based facial detection via YuNet.
- 5-point landmark visualization and optional MediaPipe dense facial mesh integration.
- SFace face alignment and 128-D embedding extraction.
- Consented participant enrollment, 1:N identity recognition, and 1:1 face comparison (`comparison_records`).
- Complete cascading participant deletion UI and file cleanup.

## Phase 3 — Data Science and Machine Learning *(Upcoming)*
- Local facial dataset management and quality diagnostics.
- PCA dimensionality reduction and explained-variance analysis.
- Unsupervised clustering with K-Means and DBSCAN.
- Pairwise similarity matrices, heatmaps, ROC curves, FAR/FRR tradeoffs, and evaluation persistence (`analysis_records`, `model_evaluations`).

## Phase 4 — Advanced Interface and Visualization *(Upcoming)*
- Interactive 3D Face Universe embedding explorer powered by real PCA projections in React Three Fiber.
- Rich Plotly analytics dashboards and cross-filtered dataset inspection.
- Refined landmark overlays and dataset comparison views.

## Phase 5 — Integration, Testing, and Release *(Upcoming)*
- End-to-end automated testing across backend, frontend, and live demo flows.
- Performance tuning on CPU/integrated graphics.
- Final academic documentation, demonstration dataset guide, and release packaging.
