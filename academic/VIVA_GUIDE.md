# FACEPRINT V2 — Viva Guide (Project-Specific)

Focused strictly on **what FACEPRINT V2 actually implements** — algorithms, formulas, inputs/outputs, limitations, and likely faculty examination questions.

---

## 1. Core Algorithms & Formulas

### Cosine Similarity & L2 Normalization (`backend/app/vision/embedder.py`)
- **Input:** Two 128-D SFace embedding vectors $u, v \in \mathbb{R}^{128}$.
- **Normalization:** $\hat{u} = \frac{u}{\|u\|_2}$, rejecting zero-norm or non-finite (`NaN`/`Inf`) vectors.
- **Cosine Similarity:** $\cos(\theta) = \hat{u} \cdot \hat{v} \in [-1, 1]$.
- **Euclidean Distance:** $d_2 = \|\hat{u} - \hat{v}\|_2 = \sqrt{2(1 - \cos\theta)}$ (for unit vectors).
- **Important:** Cosine similarity is a **geometric angle metric**, **not** a probability or accuracy percentage.

### Data Cleaning & Outlier Detection (`backend/app/analytics/research_lab.py`)
- **IQR rule:** Flag sample $x$ when $x < Q_1 - k \cdot \text{IQR}$ or $x > Q_3 + k \cdot \text{IQR}$ (default $k = 1.5$).
- **Z-score rule:** Flag when $|x - \mu| / \sigma > t$ (default $t = 3.0$). Constant features ($\sigma = 0$) safely report 0 outliers.
- **Scaling formulas:**
  - Min-Max: $x' = (x - \min) / (\max - \min)$
  - Z-score: $z = (x - \mu) / \sigma$
  - Robust: $x' = (x - \text{median}) / \text{IQR}$
  - Log: $x' = \ln(1 + x)$ (shifted safely if $\min < 0$)

### Dimensionality Reduction (`backend/app/analytics/feature_lab.py`)
- **PCA (centered, unsupervised):** $X_{\text{centered}} = U \Sigma V^\top$, $Z = X_{\text{centered}} V_k$. Preserves maximum global variance; reports scree plot, 90%/95% thresholds, and Frobenius reconstruction error $\|X - \hat{X}\|_F$.
- **LDA (supervised exploratory):** Maximizes $J(W) = \frac{\det(W^\top S_B W)}{\det(W^\top S_W W)}$. Strictly bounded by $\min(d, C - 1)$. With 3 participants, max components = **2**. **100% discriminant variance does NOT mean 100% recognition accuracy.**
- **TruncatedSVD (uncentered):** $X \approx U_k \Sigma_k V_k^\top$. Reports squared singular-value energy (distinct from centered PCA variance).
- **t-SNE (non-linear, exploratory only):** Minimizes $KL(P \| Q)$ between high-D Gaussian and low-D Student-$t$ neighbourhoods. Has **no** explained variance and is **never** used for recognition or classification.

### Clustering (`backend/app/analytics/clustering.py`)
- **K-Means:** Minimizes within-cluster squared distance (inertia); evaluated with Silhouette score, Davies-Bouldin index, ARI, and NMI.
- **DBSCAN:** Density-based; discovers clusters automatically and labels low-density samples as noise (`-1`).
- **Agglomerative Hierarchical Clustering:** Bottom-up merging using linkage criteria; dendrogram visualizes correlation distances $1 - |r|$.

### Supervised Classification & Regression (`backend/app/analytics/model_lab.py`)
- **Classifiers (128-D embeddings):** KNN, Logistic Regression (`alpha` regularization), SVM (RBF kernel), Decision Tree, Random Forest, and Cosine Centroid Baseline.
- **Regressors (quality/orientation → cross-session similarity):** Mean Baseline, Multiple Linear Regression (OLS), Ridge (L2), and Lasso (L1). Evaluated via MAE, RMSE, and $R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}$ (negative $R^2$ is valid and means worse than predicting the mean).

### Verification (`backend/app/analytics/verification.py`)
- **Genuine pairs:** Same participant, **different** enrollment sessions.
- **Impostor pairs:** Different participants, **different** enrollment sessions.
- **Rates at threshold $\tau$:**
  - $\text{FAR}(\tau) = P(\text{impostor score} \ge \tau)$
  - $\text{FRR}(\tau) = P(\text{genuine score} < \tau)$
  - $\text{TAR}(\tau) = 1 - \text{FRR}(\tau)$
- **EER:** Point where $\text{FAR} \approx \text{FRR}$.

---

## 2. Likely Faculty Viva Questions & Crisp Answers

1. **Why didn't you use random `train_test_split` on your facial samples?**  
   Because adjacent webcam frames from the same enrollment session are nearly identical (same lighting, background, clothing). Random splitting causes severe **data leakage** and artificially inflated accuracy. FACEPRINT strictly splits by **entire enrollment session**.

2. **How do you prevent preprocessing leakage?**  
   Inside `model_lab.py`, every scaler, feature selector, and dimensionality reducer (`StandardScaler`, `VarianceThreshold`, `SelectKBest`, `PCA`, `SVD`, `LDA`) is placed inside a Scikit-learn `Pipeline` and fitted **exclusively on the training session**.

3. **Why is your regression `R²` negative on the real dataset?**  
   Because OLS (`R² = -0.640` on `P02` with `n=24` train / `n=24` test) overfits small single-participant quality metadata across changing sessions. Ridge regularization improves it (`R² = -0.345`), and Lasso shrinks weak predictors to zero (matching the mean baseline). Reporting negative `R²` honestly demonstrates understanding of generalization.

4. **Why does LDA show 100% explained variance with 3 participants?**  
   LDA finds at most $C - 1 = 2$ discriminant axes for $C = 3$ classes. Its `explained_variance_ratio_` measures the fraction of *between-class discriminant energy* contained inside those $C - 1$ axes — it always sums to 100% when all $C - 1$ axes are kept, and does **not** mean 100% of the 128-D input or 100% test accuracy.

5. **Is cosine similarity `0.85` an 85% probability that two photos are the same person?**  
   No. It is the cosine of the angle between two unit-normalized 128-D vectors. Probability calibration requires large independent labeled cohorts.

6. **How is user biometric privacy protected?**  
   All processing runs locally on CPU with zero cloud APIs. Raw webcam frames are processed in memory and never saved. Databases live outside OneDrive and Git (`%LOCALAPPDATA%\FACEPRINT\` for V1 and `%LOCALAPPDATA%\FACEPRINT-RESEARCH-LAB\` for V2). The GitHub repo contains zero DBs, images, embeddings, or model binaries.

7. **Why did you keep the V1 database separate from V2?**  
   To guarantee that experimental Research Lab work never modifies or risks the stable V1 checkpoint (`dabfc21`). Cloning V1 → V2 requires explicit participant consent and uses SQLite's backup API with V1 opened strictly read-only (`?mode=ro`).

8. **What is the difference between verification (1:1) and identification (1:N)?**  
   Verification compares one face against **one** claimed identity using a similarity threshold (evaluated with ROC/FAR/FRR). Identification compares one face against **all** enrolled profiles and must also handle unknown faces and ambiguous close matches.
