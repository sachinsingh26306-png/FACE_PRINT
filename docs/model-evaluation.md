# Model Evaluation & Verification

## Classification Metrics
For valid multi-session splits, Faceprint reports:
- **Training, Validation, and Independent Test Accuracy**
- **Session-Level Majority-Vote Accuracy**
- **Macro Precision, Macro Recall, Macro F1-Score**
- **Confusion Matrix & Per-Class Support/Metrics**
- **Overfitting Gap** (`train_accuracy - val_or_test_accuracy`, flagging gaps `> 0.12`)
- **Training and Inference Durations (ms)**

## 1:1 Facial Verification (`verification.py`)
Distinct from 1:N identification:
- **Genuine pairs**: same participant across **independent enrollment sessions**.
- **Impostor pairs**: different participants across **independent enrollment sessions**.
- Zero self-comparisons and zero duplicate pairs.
- Metrics computed: genuine/impostor score distributions, **ROC curve**, **ROC-AUC**, **FAR** (False Acceptance Rate), **FRR** (False Rejection Rate), **TAR** (`1 - FRR`), and **EER** (Equal Error Rate where `FAR ≈ FRR`).
- Candidate thresholds are **never applied automatically** to the live system (which preserves its documented provisional SFace cosine threshold of `0.40`).

## Dataset Limitations
- Small local academic datasets have high statistical variance and correlated frames within sessions.
- High accuracy on 2–4 participants **does not** demonstrate real-world generalization, demographic fairness, or spoof/liveness resistance.
- Cosine similarity is a geometric vector metric, **not** a probability or accuracy percentage.
