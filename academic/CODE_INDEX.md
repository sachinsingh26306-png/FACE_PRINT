# FACEPRINT V2 — Source Code Index

Quick navigation guide for faculty demonstrations. Clearly separates **Foundations of Data Science** modules from **Computer Vision**, **API**, **Database**, and **Frontend** infrastructure.

---

## 1. Foundations of Data Science Core (`backend/app/analytics/`)

| Subject Topic | File | Key Functions / Classes & Lines |
| --- | --- | --- |
| **Dataset Extraction & Validation** | [`dataset.py`](../backend/app/analytics/dataset.py) | `ExtractedDataset` (`L35-L107`), `extract_dataset` (`L120-L264`), `build_synthetic_dataset` (`L267-L350`) |
| **Dataset Explorer (Pandas Table)** | [`explorer.py`](../backend/app/analytics/explorer.py) | `compute_explorer_payload` (`L53-L257`) |
| **Descriptive Stats & Correlations** | [`eda.py`](../backend/app/analytics/eda.py) | `compute_dataset_summary` (`L15-L61`), `compute_data_quality` (`L96-L122`), `compute_descriptive_stats` (`L125-L155`), `compute_correlations` (`L158-L208`) |
| **Cleaning, Scaling, Pandas & Guided Experiments** | [`research_lab.py`](../backend/app/analytics/research_lab.py) | `_series_stats` (`L36-L86`), `_compute_outliers` (`L89-L168`), `compute_cleaning_diagnostics` (`L171-L213`), `_apply_single_transform` (`L216-L263`), `apply_preprocessing_pipeline` (`L275-L454`), `run_pandas_operation` (`L457-L572`), `compute_eda_exploration` (`L575-L672`), `compute_research_experiments` (`L675-L859`) |
| **Engineered Analytical Features** | [`features.py`](../backend/app/analytics/features.py) | `compute_engineered_features` (`L10-L138`) |
| **Feature Selection, Interactions & DR (PCA, LDA, SVD, t-SNE)** | [`feature_lab.py`](../backend/app/analytics/feature_lab.py) | `compute_feature_extraction_overview` (`L61-L170`), `compute_feature_selection` (`L173-L293`), `compute_interaction_features` (`L296-L373`), `_run_pca_internal` (`L376-L419`), `_run_lda_internal` (`L422-L460`), `_run_svd_internal` (`L463-L499`), `_run_tsne_internal` (`L502-L555`), `compare_dr_algorithms` (`L583-L627`) |
| **PCA Projection Service** | [`reduction.py`](../backend/app/analytics/reduction.py) | `compute_pca_projection` (`L12-L96`) |
| **Clustering (K-Means, DBSCAN, Agglomerative)** | [`clustering.py`](../backend/app/analytics/clustering.py) | `_safe_eval` (`L21-L55`), `compute_clustering_analysis` (`L58-L172`) |
| **Face Universe Alignment & 128-D Neighbours** | [`universe.py`](../backend/app/analytics/universe.py) | `_compute_cluster_maps` (`L33-L130`), `compute_universe_payload` (`L158-L324`), `compute_sample_neighbors` (`L327-L389`) |
| **Classification Baseline Suite** | [`classification.py`](../backend/app/analytics/classification.py) | `_CosineCentroidBaseline` (`L34-L56`), `_session_aware_split` (`L59-L84`), `run_classification_experiments` (`L87-L259`) |
| **Model Lab (Classification & Regression)** | [`model_lab.py`](../backend/app/analytics/model_lab.py) | `compute_dataset_readiness` (`L74-L134`), `_build_session_split` (`L137-L192`), `_build_preprocessing_steps` (`L195-L241`), `train_classification_experiment` (`L336-L456`), `compare_classification_models` (`L459-L517`), `run_regression_experiment` (`L564-L681`), `compare_regression_models` (`L684-L706`) |
| **Biometric Verification (ROC, AUC, EER, FAR/FRR)** | [`verification.py`](../backend/app/analytics/verification.py) | `_build_cross_session_pairs` (`L21-L51`), `_compute_eer` (`L62-L71`), `run_verification_evaluation` (`L74-L241`) |
| **Similarity Recommendations** | [`recommendations.py`](../backend/app/analytics/recommendations.py) | `compute_similarity_recommendations` (`L14-L73`) |
| **Hierarchical Heatmaps & Deterministic Findings** | [`research_findings.py`](../backend/app/analytics/research_findings.py) | `compute_eda_visual_extras` (`L59-L131`), `compute_research_findings` (`L134-L302`) |
| **Dataset-Hash Analytics Cache** | [`cache.py`](../backend/app/analytics/cache.py) | `AnalyticsCache` (`L10-L39`) |

---

## 2. Computer Vision Pipeline (`backend/app/vision/`)
- **Embedding math (NumPy):** [`embedder.py`](../backend/app/vision/embedder.py) — `validate_and_normalize` (`L32-L46`), `cosine_similarity` (`L55-L59`), `euclidean_distance` (`L62-L66`), `compute_representative_embedding` (`L69-L76`)
- **Frame quality features:** [`quality.py`](../backend/app/vision/quality.py) — `assess_face_quality` (`L76-L188`)
- **Face detection (YuNet):** [`detector.py`](../backend/app/vision/detector.py)
- **Dense landmarks & head pose (MediaPipe):** [`landmarker.py`](../backend/app/vision/landmarker.py)
- **Guided enrollment state machine:** [`enrollment.py`](../backend/app/vision/enrollment.py)
- **Live recognition matching:** [`recognition.py`](../backend/app/vision/recognition.py)
- **Group photo multi-face matching:** [`group_compare.py`](../backend/app/vision/group_compare.py)
- **Singleton pipeline orchestration:** [`pipeline.py`](../backend/app/vision/pipeline.py)

---

## 3. API Layer (`backend/app/api/routes/`)
- Analytics: [`analytics.py`](../backend/app/api/routes/analytics.py)
- Research Lab (Phase 6.2 & 6.5): [`research_lab.py`](../backend/app/api/routes/research_lab.py)
- Feature Engineering Lab (Phase 6.3): [`feature_lab.py`](../backend/app/api/routes/feature_lab.py)
- Model Lab (Phase 6.4): [`model_lab.py`](../backend/app/api/routes/model_lab.py)
- Compare & Group Photo: [`compare.py`](../backend/app/api/routes/compare.py)
- Realtime WebSockets: [`ws.py`](../backend/app/api/routes/ws.py)
- Database Integrity / Backup / Clone: [`database.py`](../backend/app/api/routes/database.py)

---

## 4. Database & Storage Infrastructure (`backend/app/database/`)
- Schema models: [`models.py`](../backend/app/database/models.py)
- Engine & SQLite pragmas: [`session.py`](../backend/app/database/session.py)
- Integrity checks & SQLite Backup API: [`backup.py`](../backend/app/database/backup.py)
- Experimental V2 DB isolation & read-only V1 clone: [`experimental.py`](../backend/app/database/experimental.py)

---

## 5. Frontend Visualization & Research Lab (`frontend/src/`)
- Research Lab shell & Dataset tab: [`ResearchLabPage.tsx`](../frontend/src/pages/ResearchLabPage.tsx)
- Preprocessing tab: [`PreprocessingTab.tsx`](../frontend/src/features/research/PreprocessingTab.tsx)
- EDA tab (heatmaps, clustered heatmap, facet grid): [`EdaTab.tsx`](../frontend/src/features/research/EdaTab.tsx)
- Feature Engineering tab: [`FeatureEngineeringTab.tsx`](../frontend/src/features/research/FeatureEngineeringTab.tsx)
- Model Lab tab: [`ModelLabTab.tsx`](../frontend/src/features/research/ModelLabTab.tsx)
- Verification threshold slider: [`VerificationTab.tsx`](../frontend/src/features/research/VerificationTab.tsx)
- Guided Experiments tab: [`ExperimentsTab.tsx`](../frontend/src/features/research/ExperimentsTab.tsx)
- Deterministic Research Findings tab: [`FindingsTab.tsx`](../frontend/src/features/research/FindingsTab.tsx)
- Pandas Playground: [`PandasPlayground.tsx`](../frontend/src/features/research/PandasPlayground.tsx)
- Shared theme-aware Plotly wrapper: [`PlotlyChart.tsx`](../frontend/src/components/PlotlyChart.tsx)
- 3D Face Universe (Three.js / R3F): [`UniversePage.tsx`](../frontend/src/pages/UniversePage.tsx), [`UniverseCanvas3D.tsx`](../frontend/src/features/universe/UniverseCanvas3D.tsx)
