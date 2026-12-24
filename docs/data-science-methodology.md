# Data Science Methodology

Faceprint treats facial recognition as a reproducible local-first data science workflow built directly on real SFace embeddings extracted from consented enrollment sessions.

## Pipeline Overview

1. **Extraction (`backend/app/analytics/dataset.py`)**
   - Reads `participants`, `enrollment_sessions`, and `face_embeddings` read-only from `%LOCALAPPDATA%\FACEPRINT\faceprint.db`.
   - Replaces real participant names with deterministic pseudonymous codes (`P01`, `P02`, ...) and session IDs with (`S01`, `S02`, ...).
   - Never exposes raw 128-D vectors through frontend analytics endpoints.

2. **Validation & Cleaning**
   - Flags and excludes malformed byte lengths, non-128-D vectors, `NaN`/`Inf` values, and zero-norm (`<= 1e-8`) embeddings from experiments.
   - Reports exact counts of excluded samples, missing feature values, zero-variance features, exact duplicates, and near-duplicates (`cosine > 0.9999`).
   - Original biometric rows are **never silently deleted**. Legitimate pose/lighting variations are retained rather than stripped as statistical outliers.

3. **Exploratory Data Analysis (`eda.py`)**
   - Descriptive statistics (mean, median, standard deviation, variance, min, max, Q1, Q3, IQR, missing count).
   - Participant and pose distributions plus class imbalance ratio.
   - Pearson and Spearman correlation matrices across numerical quality features.
   - Explicit caveat: `quality_score` is computed from `brightness`, `contrast`, `sharpness`, `face_ratio`, `center_offset`, and `detection_score`, so strong correlations with `quality_score` reflect the scoring formula rather than independent causal effects.

4. **Analytical Feature Engineering (`features.py`)**
   - Within-participant centroid spread, between-participant centroid separation, nearest-neighbor similarity, pose angle consistency, session-to-session centroid drift, quality consistency, and same-session sample redundancy.
   - These descriptive features are kept **strictly separate** from supervised classifier inputs to prevent target leakage.
