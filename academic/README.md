# FACEPRINT V2 — Academic Submission & FDS Companion

This folder provides a **read-only academic presentation layer** for **FACEPRINT V2** (`v2.0.0-research-lab`, commit `08d0231`), designed for Foundations of Data Science (FDS) practical examinations, project demonstrations, and faculty viva reviews.

No application files were moved, renamed, refactored, or modified to create this folder.

## Contents

| File | Purpose |
| --- | --- |
| [`FACEPRINT_FDS.ipynb`](./FACEPRINT_FDS.ipynb) | Sequential, classroom-friendly 16-section executable Jupyter notebook covering every implemented FDS concept |
| [`SYLLABUS_MAPPING.md`](./SYLLABUS_MAPPING.md) | Maps each FDS syllabus module to exact source files, functions, line numbers, and notebook sections |
| [`CODE_INDEX.md`](./CODE_INDEX.md) | Fast navigation guide separating Data Science code from Computer Vision, API, Database, and Frontend infrastructure |
| [`VIVA_GUIDE.md`](./VIVA_GUIDE.md) | Concise project-specific explanations of algorithms, formulas, inputs/outputs, leakage safeguards, and likely viva questions |
| [`requirements.txt`](./requirements.txt) | Exact Python packages required to run the academic notebook independently |

## Running `FACEPRINT_FDS.ipynb`

### Synthetic Demo Mode (safe for public / classroom demonstrations)
Uses `build_synthetic_dataset()` from [`backend/app/analytics/dataset.py`](../backend/app/analytics/dataset.py) — zero private biometric data required:

```powershell
cd academic
$env:FACEPRINT_NOTEBOOK_SYNTHETIC="1"
..\backend\.venv\Scripts\python.exe -m jupyter notebook FACEPRINT_FDS.ipynb
```

### Local Consented Dataset Mode (private machine only)
Reads `%LOCALAPPDATA%\FACEPRINT-RESEARCH-LAB\faceprint.db` (read-only) when `FACEPRINT_NOTEBOOK_SYNTHETIC=0` (default only if the local DB exists; otherwise automatically falls back to clearly labeled synthetic demo data):

```powershell
cd academic
$env:FACEPRINT_NOTEBOOK_SYNTHETIC="0"
..\backend\.venv\Scripts\python.exe -m jupyter notebook FACEPRINT_FDS.ipynb
```

> **Privacy reminder:** Never commit executed notebook outputs containing real participant names, facial images, biometric embeddings, or database files to GitHub. `FACEPRINT_FDS.ipynb` is intentionally committed with cleared outputs.

## In VS Code
1. Open [`FACEPRINT_FDS.ipynb`](./FACEPRINT_FDS.ipynb).
2. Select the Python kernel: `backend\.venv\Scripts\python.exe`.
3. Click **Run All**.
