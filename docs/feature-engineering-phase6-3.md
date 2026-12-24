# Faceprint V2 — Feature Engineering & Dimensionality Reduction Lab (Phase 6.3)

Phase 6.3 adds the **Feature Engineering** tab inside **Research Lab** (`/research-lab`) on `experimental/research-lab`.

## Modules & Endpoints (`/api/feature-lab/*`)
- Engine: `backend/app/analytics/feature_lab.py`
- Routes: `backend/app/api/routes/feature_lab.py`
- UI: `frontend/src/features/research/FeatureEngineeringTab.tsx`

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/feature-lab/extraction` | `GET` | Extraction pipeline explanation + analytical features (orientation magnitude, NN similarity, cross-session distance, pose consistency) |
| `/api/feature-lab/selection` | `POST` | Manual, Variance Threshold, Correlation redundancy, and supervised ANOVA F-score feature selection (protected IDs blocked) |
| `/api/feature-lab/interactions` | `GET` | Derived metadata features (`head_orientation_magnitude`, `brightness_x_contrast`, `combined_pose_deviation`) |
| `/api/feature-lab/reduce` | `POST` | Interactive PCA, LDA (`min(d, C-1)`), uncentered TruncatedSVD, and exploratory t-SNE |
| `/api/feature-lab/compare` | `GET` | Side-by-side comparison of PCA, LDA, SVD, and t-SNE using legitimate method-specific metrics |
| `/api/feature-lab/pipeline-config` | `GET`/`POST` | Persistent reusable pipeline config for Phase 6.4 model training (stored outside Git in `%LOCALAPPDATA%\FACEPRINT-RESEARCH-LAB\pipeline_config.json`) |

## Formulas & Scientific Boundaries
- **PCA (centered, unsupervised):** `X_centered = U Σ Vᵀ; Z = X_centered V_k`. Reports explained variance, scree plot, 90%/95% component thresholds, and Frobenius reconstruction error.
- **LDA (supervised exploratory):** Maximizes `J(W) = det(Wᵀ S_B W) / det(Wᵀ S_W W)` with `solver="svd"`. Max components strictly bounded by `min(n_features, n_classes - 1)`. Must be fitted on training data only during Phase 6.4.
- **TruncatedSVD (uncentered, unsupervised):** `X ≈ U_k Σ_k V_kᵀ`. Reports singular values, squared singular-value energy (distinct from centered variance), and Frobenius reconstruction error.
- **t-SNE (non-linear, exploratory only):** Minimizes KL divergence between local neighbourhood distributions. Reports no explained variance and is never used for recognition or classification.
