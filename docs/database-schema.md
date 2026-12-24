# Database Schema

FACEPRINT uses a local **SQLite** database at `data/faceprint.db` managed by **SQLAlchemy 2.0**. Every connection enables `PRAGMA foreign_keys=ON` and `WAL` journal mode.

## Phase 1 Foundation Tables (Implemented)

### `app_metadata`
Tracks schema initialization and version metadata.

| Column | Type | Notes |
| --- | --- | --- |
| `key` | `VARCHAR(64)` PK | e.g. `schema_version`, `initialized_at` |
| `value` | `TEXT` NOT NULL | Metadata value |
| `updated_at` | `DATETIME` | UTC timestamp |

### `participants`
Stores consented participant profiles for future enrollment and recognition.

| Column | Type | Notes |
| --- | --- | --- |
| `id` | `VARCHAR(36)` PK | UUID |
| `display_name` | `VARCHAR(120)` NOT NULL | Human-readable label |
| `external_label` | `VARCHAR(64)` NULL, IDX | Optional academic dataset ID |
| `consent_given` | `BOOLEAN` NOT NULL | Explicit consent flag |
| `consent_recorded_at` | `DATETIME` NULL | UTC timestamp of consent |
| `consent_notes` | `TEXT` NULL | Optional consent context |
| `created_at` / `updated_at` | `DATETIME` | UTC timestamps |

Deleting a row from `participants` **cascades (`ON DELETE CASCADE`)** to all related rows in `face_images` and `face_embeddings`, ensuring complete local biometric data erasure.

### `face_images`
Stores metadata for local facial images. Raw image files remain on disk under gitignored `data/` folders rather than bloating SQLite.

| Column | Type | Notes |
| --- | --- | --- |
| `id` | `VARCHAR(36)` PK | UUID |
| `participant_id` | `VARCHAR(36)` FK NULL | References `participants.id` (`ON DELETE CASCADE`) |
| `file_path` | `VARCHAR(512)` NOT NULL | Project-relative path |
| `original_filename` | `VARCHAR(255)` NOT NULL | Uploaded filename |
| `sha256_hash` | `VARCHAR(64)` NOT NULL, IDX | Integrity & deduplication hash |
| `width` / `height` | `INTEGER` NULL | Pixel dimensions |
| `source_type` | `VARCHAR(32)` NOT NULL | `upload`, `webcam`, or `dataset` |
| `created_at` | `DATETIME` | UTC timestamp |

### `face_embeddings`
Stores serialized facial feature vectors (e.g., 128-D `float32` SFace vectors).

| Column | Type | Notes |
| --- | --- | --- |
| `id` | `VARCHAR(36)` PK | UUID |
| `face_image_id` | `VARCHAR(36)` FK NOT NULL | References `face_images.id` (`ON DELETE CASCADE`) |
| `participant_id` | `VARCHAR(36)` FK NULL | References `participants.id` (`ON DELETE CASCADE`) |
| `model_name` | `VARCHAR(64)` NOT NULL | e.g. `sface` |
| `model_version` | `VARCHAR(64)` NOT NULL | e.g. `2021dec` |
| `embedding_dim` | `INTEGER` NOT NULL | Vector dimension (128 for SFace) |
| `embedding_blob` | `BLOB` NOT NULL | Serialized NumPy `float32` bytes |
| `l2_norm` | `FLOAT` NULL | Cached vector norm |
| `detection_score` | `FLOAT` NULL | YuNet confidence score |
| `bbox_json` / `landmarks_json` | `TEXT` NULL | Serialized detection geometry |
| `created_at` | `DATETIME` | UTC timestamp |

## Planned Tables (Phases 2–3, Not Yet Created)

- **`comparison_records`** (Phase 2): `id`, `embedding_a_id` (FK cascade), `embedding_b_id` (FK cascade), `metric` (`cosine`/`l2`), `score`, `threshold`, `is_match`, `model_name`, `created_at`.
- **`analysis_records`** (Phase 3): `id`, `analysis_type` (`pca`/`kmeans`/`dbscan`/`stats`), `parameters_json`, `summary_json`, `sample_count`, `status`, `created_at`.
- **`model_evaluations`** (Phase 3): `id`, `analysis_id` (FK set null), `model_name`, `evaluation_type` (`roc`/`confusion_matrix`/`silhouette`), `metrics_json`, `dataset_summary_json`, `created_at`.
