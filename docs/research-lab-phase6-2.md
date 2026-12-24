# Faceprint V2 — Research Lab (Phase 6.2)

Phase 6.2 extends **Research Lab** (`/research-lab`) on `experimental/research-lab` with interactive data cleaning, reversible preprocessing, Pandas data manipulation, exploratory data analysis (EDA), and session-independent guided research experiments.

## Architecture & Safety Guarantees
- **Isolated storage:** Uses `%LOCALAPPDATA%\FACEPRINT-RESEARCH-LAB\faceprint.db` (outside OneDrive, Git, and V1 storage).
- **Non-destructive preprocessing:** Original collected records and 128-D SFace embeddings are never modified. All transformations operate on in-memory copies of the validated metadata `DataFrame` and are fully reversible (Undo / Reset workspace).
- **Leakage prevention:** Full-dataset scalers are explicitly labeled as descriptive previews only. Guided Experiments A & B construct per-participant reference templates strictly from **other independent enrollment sessions** (leave-one-session-out).

## Implemented API Endpoints (`/api/research-lab/*`)
| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/research-lab/diagnostics` | `GET` | Missing, duplicate, invalid, non-finite, zero-variance, dtype inspection, and IQR / Z-score outlier preview |
| `/api/research-lab/preprocess/preview` | `POST` | Applies ordered reversible operations (`impute_missing`, `drop_duplicates`, `drop_outliers`, `transform_feature`, `encode_categorical`) returning original vs transformed stats & histogram bins |
| `/api/research-lab/pandas-demo` | `POST` | Real Pandas operations (`select_columns`, `filter_rows`, `sort_rows`, `groupby_agg`, `rank_samples`, `pivot_table`, `melt_table`, `merge_metadata`) |
| `/api/research-lab/eda` | `GET` | Descriptive statistics (`count`, `mean`, `median`, `mode`, `variance`, `std`, `q25`, `q75`, `iqr`, `min`, `max`, `skewness`), Pearson/Spearman correlations, KDE density, grouped chart series, and correlation heatmap |
| `/api/research-lab/experiments` | `GET` | Experiment A (lighting/brightness vs cross-session similarity) and Experiment B (head pose vs cross-session similarity) |

## Transformation Formulas
- **Min-Max normalization:** `x' = (x - min(x)) / (max(x) - min(x))` (constant features scaled safely to `0.0`)
- **Z-score standardization:** `z = (x - μ) / σ` (constant features standardized safely to `0.0`)
- **Robust scaling:** `x' = (x - median(x)) / IQR(x)` (constant IQR scaled safely to `0.0`)
- **Logarithmic transform:** `x' = ln(1 + x)` (auto-shifted when `min(x) < 0`)
- Protected identifier columns (`sample_id`, `participant_code`, `session_code`, `captured_at`) are never transformed as numerical features.
