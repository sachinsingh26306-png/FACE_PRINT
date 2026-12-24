# Faceprint V2 — Model Lab (Phase 6.4)

Phase 6.4 adds the **Model Lab** tab inside **Research Lab** (`/research-lab`) on `experimental/research-lab`.

## Modules & Endpoints (`/api/model-lab/*`)
- Engine: `backend/app/analytics/model_lab.py`
- Routes: `backend/app/api/routes/model_lab.py`
- UI: `frontend/src/features/research/ModelLabTab.tsx`

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/model-lab/readiness` | `GET` | Dataset eligibility counts, sessions per participant, excluded reasons, and available split strategies |
| `/api/model-lab/train/classification` | `POST` | Trains one session-aware classifier (`knn`, `logistic_regression`, `svm`, `decision_tree`, `random_forest`, `cosine_centroid`) with optional train-only pipeline steps |
| `/api/model-lab/compare/classification` | `POST` | Compares all 6 classifiers on identical eligible participants and session splits |
| `/api/model-lab/train/regression` | `POST` | Trains one cross-session similarity regressor (`mean_baseline`, `linear_regression`, `ridge`, `lasso`) requiring ≥ 3 sessions |
| `/api/model-lab/compare/regression` | `GET` | Compares all 4 regressors on identical independent-session splits |
| `/api/model-lab/predict` | `POST` | Voluntary closed-set prediction demo on one uploaded face using a cached experimental classifier |
| `/api/model-lab/history` | `GET` | Reads aggregate experiment history (`%LOCALAPPDATA%\FACEPRINT-RESEARCH-LAB\experiment_history.json`) with staleness flags |

## Leakage Safeguards
- Entire enrollment sessions are separated — never randomly splitting adjacent webcam frames.
- Every scaler, feature selector, and dimensionality reduction transformer (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `VarianceThreshold`, `SelectKBest`, `PCA`, `TruncatedSVD`, `LDA`) is fitted strictly inside a Scikit-learn `Pipeline` on **training data only**.
- `t-SNE` is explicitly rejected for supervised classification and regression pipelines.
- No participant IDs, session IDs, names, or timestamps are ever used as model input features.
- Production recognition (`0.40` provisional threshold) and original 128-D embeddings are never overwritten.
