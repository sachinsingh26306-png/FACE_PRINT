# Faceprint — Viva & Academic Defense Questions (35 Q&As)

### 1. What is the difference between pretrained models and models trained in Faceprint?
**YuNet**, **MediaPipe Face Landmarker**, and **SFace** are pretrained deep neural networks downloaded from official repositories (OpenCV Zoo and Google AI Edge) and run purely for CPU inference. **K-Means**, **DBSCAN**, **Agglomerative**, **PCA**, **KNN**, **Logistic Regression**, **Linear SVM**, and **Random Forest** are fitted inside Faceprint directly on the locally enrolled 128-D embeddings.

### 2. Why is NumPy used in Faceprint?
NumPy stores 128-D facial embeddings as contiguous `float32` arrays, computes fast vectorized dot products (cosine similarity), L2 norms, pairwise similarity matrices, Euclidean distances, and matrix projections (`X @ X.T`).

### 3. Why is Pandas used in Faceprint?
Pandas organizes pseudonymized metadata (`sample_id`, `participant_code`, `session_code`, `pose_category`, quality metrics) into DataFrames for groupby aggregations, missing-value auditing, descriptive statistics (`mean`, `median`, `IQR`), correlation matrices, and session-aware split masks.

### 4. What does YuNet do?
YuNet (`face_detection_yunet_2023mar.onnx`) is a lightweight anchor-free CNN face detector. Given a `640×480` frame, it outputs bounding boxes, detection confidence scores, and 5 facial keypoints (eyes, nose tip, mouth corners).

### 5. What does MediaPipe Face Landmarker do?
MediaPipe Face Landmarker (`face_landmarker.task`) detects 478 dense 3D facial landmarks and a `4×4` facial transformation matrix via LiteRT XNNPACK on CPU. Faceprint decomposes the rotation submatrix into `yaw`, `pitch`, and `roll` angles for guided pose enrollment.

### 6. What happens if MediaPipe fails to load?
Faceprint degrades gracefully to a YuNet 5-point keypoint fallback that estimates approximate geometric yaw, pitch, and roll from eye, nose, and mouth ratios while marking the backend explicitly as `yunet_fallback`.

### 7. What does SFace do?
SFace (`face_recognition_sface_2021dec.onnx`) takes an aligned `112×112` facial crop from YuNet keypoints and produces a 128-dimensional feature vector (embedding) representing facial geometry and identity cues.

### 8. What is a facial embedding?
A compact numerical vector $v \in \mathbb{R}^{128}$ produced by a neural network such that images of the same person map close together in vector space, while images of different people map farther apart.

### 9. Why do we L2-normalize every embedding?
Normalizing $\hat{v} = v / \|v\|_2$ places every vector on the unit hypersphere ($\|\hat{v}\|_2 = 1$). This removes raw magnitude variations and simplifies cosine similarity directly to the dot product $\hat{a} \cdot \hat{b}$.

### 10. What is cosine similarity?
Cosine similarity measures the angle between two vectors: $\cos\theta = \frac{a \cdot b}{\|a\|\|b\|} \in [-1, 1]$. Values near `1` indicate aligned vectors (similar faces); values near `0` indicate orthogonal/unrelated vectors.

### 11. Is cosine similarity a probability?
No. Cosine similarity is a geometric vector metric, not a calibrated probability or percentage chance of identity match.

### 12. How are Euclidean distance and cosine similarity related on unit vectors?
For L2-normalized vectors, $\|\hat{a} - \hat{b}\|_2^2 = 2(1 - \hat{a} \cdot \hat{b})$, so Euclidean distance decreases monotonically as cosine similarity increases.

### 13. Why does Faceprint reject blurry, dark, or cropped frames during enrollment?
Low-quality samples introduce noisy embeddings that widen intra-participant variance and degrade matching reliability. Faceprint checks ROI brightness, contrast, Laplacian variance sharpness, face size ratio, edge margins, and detection confidence before accepting a frame.

### 14. How does enrollment avoid storing duplicate consecutive frames?
Within the same pose phase, Faceprint enforces both a minimum time interval (`0.28 s`) and an anti-redundancy cosine threshold (`<= 0.985`) against the previous accepted sample for that pose.

### 15. Why are 5 head poses collected during enrollment?
Collecting front, left, right, up, and down poses captures natural viewpoint variation so the participant's representative embedding better reflects real-world camera angles.

### 16. What is PCA and why is it used here?
Principal Component Analysis finds orthogonal axes (principal components) maximizing projected variance via SVD. It compresses 128-D embeddings into 2D/3D coordinates solely for visual exploration in Face Universe — never for live recognition.

### 17. What does "61.6% explained variance in 3D" mean?
It means the first three principal components retain `61.6%` of the total spread across the 128-D embeddings, while `38.4%` lies in the remaining orthogonal dimensions and is discarded in the 3D view.

### 18. Why can two points look close in 3D PCA yet be farther apart in 128-D?
Because discarding the remaining ~38% variance collapses separation along orthogonal axes onto the 2D/3D plane. Therefore, Faceprint ranks nearest neighbors strictly in the original 128-D space.

### 19. How does K-Means clustering work?
K-Means partitions data into $K$ clusters by iteratively assigning samples to the nearest centroid and recomputing centroids to minimize within-cluster squared distance (inertia).

### 20. How does DBSCAN differ from K-Means?
DBSCAN groups dense neighborhoods within radius $\varepsilon$ having at least `min_samples` neighbors. It does not require specifying $K$ upfront and explicitly isolates low-density outliers as noise (`-1`).

### 21. What is Silhouette score?
Silhouette score $s(i) = \frac{b(i)-a(i)}{\max(a(i), b(i))} \in [-1, 1]$ balances how close a point is to its own cluster ($a$) versus the nearest other cluster ($b$). Higher indicates clearer separation.

### 22. What is Adjusted Rand Index (ARI)? Is it recognition accuracy?
ARI measures agreement between unsupervised cluster assignments and known labels, adjusted for chance (`0` = random, `1` = exact grouping). It is **not** recognition accuracy because cluster numbers are arbitrary and labels are never used during fitting.

### 23. Why do we use Agglomerative Hierarchical clustering?
It builds nested clusters bottom-up by merging the closest groups using cosine distance and average linkage, offering a geometry-focused comparison against centroid-based K-Means and density-based DBSCAN.

### 24. What is the difference between 1:1 verification and 1:N identification?
**1:1 verification** checks whether two inputs belong to the same person (`genuine` vs `impostor` pair). **1:N identification** matches one query face against all $N$ enrolled profiles (and must reject unknown people).

### 25. What is data leakage in facial recognition experiments?
Data leakage occurs when information from test data influences training or preprocessing — most commonly by randomly splitting adjacent video frames from the **same capture session** across train and test sets, yielding artificially inflated scores.

### 26. How does Faceprint prevent data leakage?
Faceprint keeps entire enrollment sessions separated across splits (`Session 1 -> Train`, `Session 2 -> Validation`, `Session 3+ -> Test`), fits scalers and centroids strictly on training data, excludes participant/session IDs and timestamps from features, and excludes self-comparisons in verification.

### 27. Why did participant `[P01: 2, P02: 1, P03: 3]` originally show "insufficient data"?
The original gate checked the **global** minimum session count (`min(2, 1, 3) = 1 < 2`). Fixing it to filter per-participant eligibility allows `P01` and `P03` to be evaluated cleanly while explicitly disclosing `P02` as excluded.

### 28. What is the difference between two-session exploratory and three-session independent evaluation?
With two sessions, one trains/compares and the other tests — leaving no independent held-out set to tune thresholds without touching test data. Three sessions provide separate training, validation (calibration), and independent test sessions.

### 29. Explain FAR, FRR, TAR, and EER.
- **FAR** (False Acceptance Rate): fraction of impostor pairs incorrectly accepted (`score >= t`).
- **FRR** (False Rejection Rate): fraction of genuine pairs incorrectly rejected (`score < t`).
- **TAR** (True Acceptance Rate): `1 - FRR`.
- **EER** (Equal Error Rate): error rate at the threshold where `FAR ≈ FRR`.

### 30. What is ROC-AUC?
Area Under the Receiver Operating Characteristic Curve plots TPR vs FPR across all thresholds. `1.0` indicates perfect separation on the evaluated pairs; `0.5` corresponds to random guessing.

### 31. How do Precision, Recall, and F1-score differ?
Precision is $TP/(TP+FP)$ (how often predictions are correct), Recall is $TP/(TP+FN)$ (how many actual positives were found), and F1 is their harmonic mean. Macro-averaging treats every participant equally regardless of sample count.

### 32. Why does Faceprint not modify live thresholds automatically from small-dataset ROC results?
On only 2–4 participants, thresholds overfit heavily to those specific lighting conditions and individuals. Changing the live threshold requires a larger, independent benchmark cohort.

### 33. How does the similarity recommendation engine work?
It builds a pairwise cosine similarity matrix across representative participant embeddings and returns the top-$K$ closest other profiles, strictly excluding self-matches and making no claims about personality, kinship, or sensitive traits.

### 34. Why is the biometric database stored in `%LOCALAPPDATA%\FACEPRINT\` instead of the project folder?
Because the project resides inside OneDrive. Moving runtime SQLite storage into `%LOCALAPPDATA%` prevents automatic cloud synchronization of biometric embeddings.

### 35. What are the primary ethical and security limitations of Faceprint?
Faceprint is an educational prototype — it lacks liveness/anti-spoofing protection (vulnerable to printed photos/screens), has not been evaluated for demographic fairness, and must never be used as security-grade authentication. Consent is required before enrollment, raw photos are discarded, and full cascading deletion is supported.
