# Machine Learning Experiments

All Phase 3 experiments run locally on CPU (`n_jobs=1`, `random_state=42`) and never overwrite the live recognition engine automatically.

## 1. Dimensionality Reduction (`reduction.py`)
- **PCA** compresses 128-D L2-normalized SFace embeddings into 2D and 3D coordinates (3D only when `n_samples >= 3`) for exploration and Phase 4 visualization.
- Reports explained variance ratio, cumulative variance, and component counts preserving `90%` and `95%` variance.
- Optional **t-SNE** (`perplexity` clamped safely when `n_samples >= 15`).
- Recognition is **never** performed on 2D/3D projected coordinates.

## 2. Unsupervised Clustering (`clustering.py`)
Identity labels are **never** passed to `.fit()`; known labels are used only post-hoc for Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI).
- **K-Means**: Sweeps `K = 2..min(8, N-1)`, records inertia (elbow curve), Silhouette, Davies-Bouldin, ARI, NMI.
- **DBSCAN**: Cosine metric, sweeps `eps` in `{0.15, 0.25, 0.35, 0.45, 0.55}`, reports discovered cluster count and noise points.
- **Agglomerative Hierarchical**: Cosine metric with average linkage across candidate `K`.

## 3. Supervised Identity Classification (`classification.py`)
Models evaluated against the **Cosine Centroid Baseline**:
- **K-Nearest Neighbours** (cosine distance)
- **Logistic Regression** (`StandardScaler` + L2 regularization)
- **Linear SVM** (`StandardScaler` + linear kernel)
- **Random Forest** (`n_estimators=100`, `max_depth=12`)

### Data Leakage Prevention
- Adjacent frames from the **same enrollment session** are **never** randomly split across train and test sets.
- With **≥ 3 sessions per participant**: `Session 1 -> Train`, `Session 2 -> Validation`, `Session 3+ -> Test`.
- With **2 sessions per participant**: `Session 1 -> Train`, `Session 2 -> Test` (explicitly flags no separate validation set).
- With **< 2 sessions per participant** or **< 2 participants**: returns honest `insufficient_data` requirements rather than fabricated metrics.
- Preprocessing (`StandardScaler`) and centroids are fitted exclusively on training samples.

## 4. Similarity Recommendations (`recommendations.py`)
Computes the pairwise cosine similarity matrix between normalized representative participant embeddings and returns top-`K` nearest profiles excluding self-matches. Does not infer sensitive traits, kinship, personality, or probabilities.
