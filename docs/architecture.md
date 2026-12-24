# Architecture (`v1.0.0`)

Faceprint uses a local-first two-tier architecture bound strictly to `127.0.0.1`.

```text
Browser
  ├── Release Mode: http://127.0.0.1:8000/  (served directly by FastAPI from frontend/dist)
  └── Dev Mode:     http://127.0.0.1:5173/  (Vite dev server proxying /api + WebSockets)
        │
        ▼
FastAPI Backend (127.0.0.1:8000)
  ├── api/routes/      health, system, models, database, participants, enrollment, compare, analytics, ws
  ├── vision/          YuNet, SFace, MediaPipe Face Landmarker (+ fallback), quality, state machine, matcher
  ├── analytics/       dataset, EDA, features, PCA, clustering, classification, verification, universe, cache
  ├── database/        SQLAlchemy 2.0 + SQLite (DELETE journal, FULL sync, busy_timeout=5000, Backup API)
  ├── services/        diagnostics, model verifier, participant persistence
  └── core/            Pydantic Settings, request-ID logging, structured JSON error handlers
        │
        ├── %LOCALAPPDATA%\FACEPRINT\faceprint.db       (outside OneDrive, gitignored)
        ├── %LOCALAPPDATA%\FACEPRINT\backups\*.db       (SQLite Backup API snapshots)
        └── models\                                     (YuNet, SFace, Face Landmarker — fetched locally)
```

## Key Architectural Decisions

1. **Single Local Origin in Release Mode**: FastAPI mounts `frontend/dist/assets` and falls back to `index.html` for SPA routes while returning structured JSON `404` for unknown `/api/*` paths.
2. **Origin-Validated Binary WebSockets**: Webcam frames transfer as raw JPEG `ArrayBuffer` bytes over `/api/ws/enroll/{session_id}` and `/api/ws/recognize`, rejecting disallowed `Origin` headers with close code `4403`.
3. **Cloud-Sync Isolation**: Biometric storage defaults to `%LOCALAPPDATA%\FACEPRINT\`, safely outside OneDrive and Git.
4. **Reliable SQLite Configuration**: Single-user desktop reliability via `PRAGMA foreign_keys=ON`, `journal_mode=DELETE`, `synchronous=FULL`, `busy_timeout=5000`, read-only integrity checks, automatic startup backups (when participants exist), and confirmed restore.
5. **Lazy-Loaded Heavy Visualizations**: Three.js (`UniverseCanvas3D`) and Plotly (`plotly.min`) load on demand when visiting `/universe` or `/analytics`, keeping the homepage fast and lightweight.
6. **Clean Separation**: Pretrained inference models are strictly separated from experimental ML algorithms; live recognition thresholds (`0.40`) are never overwritten automatically.
