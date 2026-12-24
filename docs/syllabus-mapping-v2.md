# Faceprint V2 — Foundation of Data Science Syllabus Mapping

Maps all 10 FDS syllabus modules to implemented **Faceprint V2** features, libraries, mathematical concepts, and live demonstration paths (honestly noting unsupported topics).

| Module | Topic Area | Implemented Feature | Library / Stack | Key Concept / Algorithm | Demo Location |
| --- | --- | --- | --- | --- | --- |
| **I** | Data Science Foundations & Pipeline | End-to-end local CV → embeddings → ML → visual lab | FastAPI, SQLite, React | Data lifecycle, consent & privacy governance | `/` & `/research-lab` |
| **II** | Python & NumPy Arrays | 128-D L2-normalized embedding matrices, cosine similarity, Euclidean distance | NumPy | Vector norms, dot products, matrix operations | `embedder.py`, `Feature Engineering` |
| **III** | Pandas Data Manipulation | Selection, filtering, sorting, groupby/agg, rank, pivot, melt, merge | Pandas | Tabular indexing, reshaping, tidy data | `Research Lab → Dataset → View data table` |
| **IV** | Data Cleaning & Preprocessing | Missing-value imputation, duplicate/outlier detection (IQR/Z), scaling, log1p, encoding | Pandas, SciPy, Scikit-learn | Reversible transforms, constant-feature guards | `Research Lab → Preprocessing` |
| **V** | Exploratory Data Analysis | Summary stats (mean/median/mode/var/std/IQR/skew), Pearson & Spearman correlations | Pandas, SciPy, NumPy | Descriptive vs inferential caution (correlated frames) | `Research Lab → EDA` |
| **VI** | Feature Engineering & Dimensionality Reduction | Extraction overview, VarianceThreshold, Correlation filter, ANOVA F, PCA, LDA, TruncatedSVD, t-SNE | Scikit-learn, NumPy | Orthogonal variance, `min(d, C-1)`, SVD energy, KL divergence | `Research Lab → Feature Engineering` |
| **VII** | Unsupervised & Supervised ML | K-Means, DBSCAN, Agglomerative; KNN, LogReg, SVM, Decision Tree, Random Forest, Cosine Centroid; OLS, Ridge, Lasso | Scikit-learn | Session-aware splits, confusion matrix, macro F1, MAE/RMSE/`R²` | `Research Lab → Model Lab`, `/analytics`, `/universe` |
| **VIII** | Basic & Statistical Visualization | Bar, histogram, box, violin, KDE density, scatter + OLS trend, heatmaps | Plotly, Matplotlib, Seaborn | Accessible palettes, zero-baseline `R²`, PNG export | `Research Lab` tabs + `notebooks/faceprint_data_science.ipynb` |
| **IX** | Advanced & Interactive Visualization | 3D Face Universe, clustered correlation heatmap, facet grids, ROC/FAR-FRR slider | Three.js/R3F, Plotly | Instanced WebGL, SciPy dendrogram, interactive thresholds | `/universe`, `EDA`, `Verification` |
| **X** | Evaluation, Ethics & Deployment | Verification ROC-AUC/EER, local-only DB, backups, isolated V2 research DB, release ZIP | SQLite Backup API, FastAPI | Privacy-by-design, leakage prevention, limitations | `Verification`, `Findings`, `Settings` |

### Honestly Unsupported / Out-of-Scope Topics
- **Geospatial / GIS maps:** Intentionally excluded (not applicable to facial biometrics).
- **Distributed big data (Spark/Hadoop) & streaming Kafka:** Out of scope for local-first CPU-only academic hardware.
- **Liveness / anti-spoofing & security-grade authentication:** Explicitly documented as prototype limitations.
