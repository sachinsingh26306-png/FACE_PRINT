# Faceprint v1.0.0 — Academic Project Report

**Author:** Sachin Kumar Singh ([LinkedIn](https://www.linkedin.com/in/sachin-kumar-singh-037042366/))  
**Category:** Foundation of Data Science — Academic Capstone Prototype

---

## 1. Abstract
Faceprint is a local-first facial recognition, guided biometric enrollment, and data science platform engineered to run entirely on CPU hardware without cloud services or paid APIs. Combining official pretrained computer vision models (YuNet, MediaPipe Face Landmarker, and SFace) with an interactive analytics pipeline built in NumPy, Pandas, and Scikit-learn, the system demonstrates end-to-end data collection, validation, exploratory analysis, dimensionality reduction, unsupervised clustering, leak-free supervised classification, cross-session verification, and interactive 3D visualization.

## 2. Introduction
Modern facial analysis pipelines depend on deep neural networks that map images into compact numerical embedding vectors. In academic settings, students rarely inspect how raw biometric captures become machine learning datasets, how session-level leakage invalidates naive evaluations, or how 2D/3D projections distort original high-dimensional distances. Faceprint makes every stage observable locally while preserving strict participant privacy.

## 3. Problem Statement
Build a privacy-preserving, reproducible, CPU-efficient desktop web application that:
1. Captures consented, quality-controlled multi-pose facial embeddings locally without permanently storing raw photos.
2. Performs real-time local recognition and 1:1 comparison with honest provisional thresholds.
3. Evaluates embeddings rigorously using data science and ML methods without data leakage or fabricated metrics.
4. Visualizes high-dimensional structure interactively in both 2D and 3D.

## 4. Objectives
- Enforce local-only processing outside cloud-synced folders (`%LOCALAPPDATA%\FACEPRINT\`).
- Implement guided multi-pose enrollment with intelligent frame quality filtering.
- Provide modular, testable analytics APIs for EDA, PCA, clustering, classification, verification, and cosine recommendations.
- Deliver a clean, approachable consumer interface supporting Light, Dark, and System themes.

## 5. Proposed Solution
Faceprint separates pretrained computer vision inference (**YuNet**, **SFace**, **MediaPipe Face Landmarker**) from project-trained analytical experiments (**K-Means**, **DBSCAN**, **Agglomerative**, **KNN**, **Logistic Regression**, **Linear SVM**, **Random Forest**, **PCA**) behind a typed FastAPI service and React/TypeScript frontend.

## 6. System Architecture
See [architecture.md](architecture.md) for the complete architecture diagram and layer breakdown.

## 7. Dataset Collection
Data is collected voluntarily via guided webcam enrollment (`24` quality-controlled samples per session across `front: 6`, `left: 5`, `right: 5`, `up: 4`, `down: 4`). Frames failing confidence, size, centering, lighting, contrast, sharpness, pose, or anti-redundancy checks are rejected automatically. Raw photos are discarded immediately after in-memory processing.

## 8. Data Preprocessing & Validation
The extraction pipeline (`backend/app/analytics/dataset.py`) validates byte lengths, 128-D dimensions, finite values, non-zero norms, exact/near duplicates, missing metadata, and zero-variance columns. Records are pseudonymized (`P01`, `S01`, ...), and original biometric rows are never silently deleted.

## 9. Feature Engineering
Descriptive features include cosine/Euclidean distance to participant centroid, between-participant centroid separation, nearest-neighbor similarity, pose angle standard deviations, session-to-session centroid drift, quality consistency, and same-session redundancy. These descriptive features are strictly excluded from supervised classifier inputs.

## 10. Algorithms & Mathematical Concepts
- **Pretrained Inference**: YuNet (anchor-free face detector), MediaPipe Face Landmarker (478 landmarks & 4×4 transformation matrix), SFace (128-D L2-normalized embedding network).
- **Unsupervised**: PCA, K-Means, DBSCAN (cosine), Agglomerative Hierarchical (cosine, average linkage).
- **Supervised (Experimental)**: Cosine Centroid Baseline, KNN (cosine), Logistic Regression (`StandardScaler` + L2), Linear SVM (`StandardScaler` + linear kernel), Random Forest.
- **Formulas**: Documented concisely in [mathematical-foundations.md](mathematical-foundations.md).

## 11. Experimental Methodology
- **Data Leakage Prevention**: Entire enrollment sessions are separated across train, validation, and test splits; adjacent video frames are never randomly split.
- **Participant Eligibility**: Only participants with `>= 2` independent sessions enter cross-session evaluation; excluded participants are explicitly disclosed. Two-session exploratory evaluation is clearly distinguished from independent three-session calibration and testing.
- **Verification**: Cross-session genuine and impostor pairs generate ROC curves, ROC-AUC, FAR, FRR, TAR, and EER without modifying the live threshold (`0.40`).

## 12. Actual Results (Observed Local Dataset)
On the local enrolled dataset prior to Phase 5 testing:
- **Cohort**: `3` initial participants expanded to `4` participants / `7` sessions / `168` embeddings (`PRAGMA integrity_check = ok`).
- **On the `[P01: 2, P02: 1, P03: 3]` snapshot (`144` valid samples, `0` excluded)**:
  - **PCA**: `57.18%` variance in 2D, `61.59%` in 3D; `24` components for 90%, `38` for 95%.
  - **Cross-session Verification (`P01` & `P03` eligible; `P02` excluded, two-session exploratory)**: `2,000` genuine / `2,000` impostor pairs, **ROC-AUC `0.9860`**, **EER `2.6%`**.
  - **Session-separated Classification (`48` train / `72` test on `P01` & `P03`)**: All 5 classifiers reached `1.000` test accuracy and macro F1 (closed-set, 2-participant exploratory result only — does not imply real-world generalization).

## 13. Limitations
- Small local datasets produce correlated within-session observations and optimistic metrics.
- No spoof or liveness detection is implemented.
- Thresholds are provisional academic defaults pending broader independent evaluation.
- Facial recognition accuracy across diverse demographics and extreme lighting is not evaluated.

## 14. Ethical & Privacy Considerations
Informed consent is mandatory prior to enrollment. Biometric data resides strictly outside cloud-synced folders (`%LOCALAPPDATA%\FACEPRINT\`). Raw images are never saved permanently, raw embeddings are never returned via analytics APIs, and cascading participant deletion removes all sessions and embeddings.

## 15. Conclusion & Future Scope
Faceprint successfully demonstrates a complete, trustworthy, local-first facial data science workflow combining real-time computer vision, reproducible ML evaluation, and interactive 3D exploration. Future work includes larger multi-session consented cohorts, open-set unknown-rejection benchmarking, liveness/anti-spoofing research, and demographic fairness analysis.
