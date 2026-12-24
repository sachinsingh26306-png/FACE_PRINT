# Mathematical Foundations

A concise reference for academic evaluation and viva preparation.

- **Facial Embedding**: A deep neural network (SFace) maps an aligned facial crop to a vector $v \in \mathbb{R}^{128}$ capturing discriminative geometric features.
- **L2 Normalization**: $\hat{v} = \frac{v}{\|v\|_2}$, ensuring $\|\hat{v}\|_2 = 1$.
- **Cosine Similarity**: $\text{sim}(a, b) = \frac{a \cdot b}{\|a\|_2 \|b\|_2} = \hat{a} \cdot \hat{b} \in [-1, 1]$. Measures directional alignment (higher = closer).
- **Euclidean (L2) Distance**: $d(a, b) = \|a - b\|_2$. On unit vectors, $d(\hat{a}, \hat{b})^2 = 2(1 - \cos\theta)$, so Euclidean distance is monotonically related to cosine distance.
- **PCA**: Finds orthogonal principal axes maximizing projected variance via eigendecomposition/SVD of the centered covariance matrix. Cumulative explained variance is $\sum_{i=1}^k \lambda_i / \sum_{j=1}^d \lambda_j$.
- **K-Means**: Minimizes within-cluster squared distance (inertia) $\sum_{k=1}^K \sum_{x \in C_k} \|x - \mu_k\|_2^2$.
- **DBSCAN**: Groups dense neighborhoods of radius $\varepsilon$ with at least `min_samples` points and marks sparse outliers as noise (`-1`).
- **Silhouette Score**: $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$, balancing intra-cluster cohesion $a(i)$ and nearest-cluster separation $b(i)$.
- **Adjusted Rand Index (ARI) & NMI**: External measures comparing discovered clusters against known labels (adjusted for chance).
- **Precision, Recall & F1**: $\text{Precision} = \frac{TP}{TP+FP}$, $\text{Recall} = \frac{TP}{TP+FN}$, $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$.
- **Verification Error Rates**:
  - $\text{FAR}(t) = P(\text{score}_{\text{impostor}} \ge t)$
  - $\text{FRR}(t) = P(\text{score}_{\text{genuine}} < t)$
  - $\text{TAR}(t) = 1 - \text{FRR}(t)$
  - **EER**: Error rate at threshold $t^*$ where $\text{FAR}(t^*) \approx \text{FRR}(t^*)$.
- **ROC-AUC**: Area under the curve plotting $\text{TPR}$ vs $\text{FPR}$ across all thresholds (`0.5` = random guessing, `1.0` = perfect separation).
- **Overfitting & Data Leakage**: Overfitting occurs when a model memorizes training nuances rather than generalizing. Data leakage occurs when information from evaluation sessions influences training or preprocessing (e.g., splitting adjacent frames from one video session across train and test sets).
