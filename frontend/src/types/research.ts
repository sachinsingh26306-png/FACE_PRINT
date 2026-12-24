export interface NormalizedBbox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface GroupPhotoFaceResult {
  face_number: number;
  bbox: { x: number; y: number; width: number; height: number };
  normalized_bbox: NormalizedBbox;
  detection_score: number;
  cosine_similarity: number;
  euclidean_distance: number;
  brightness: number;
  sharpness: number;
  quality_flag: string | null;
  status: "matched" | "uncertain" | "other";
}

export interface GroupPhotoCompareResult {
  frame_size: [number, number];
  face_count: number;
  scored_face_count: number;
  skipped_face_count: number;
  overall_status: "matched" | "ambiguous" | "uncertain" | "not_found" | "no_faces";
  overall_label: string;
  explanation: string;
  best_similarity: number | null;
  second_best_similarity: number | null;
  matched_face_number: number | null;
  uncertain_face_numbers: number[];
  faces: GroupPhotoFaceResult[];
  quality_warnings: string[];
  thresholds: {
    reliable_match: number;
    uncertain_low: number;
    ambiguous_margin: number;
    provisional: boolean;
  };
  latency_ms: number;
  total_latency_ms?: number;
  model_version: string;
  note: string;
  reference?: {
    source: string;
    label: string;
    participant_id?: string;
    display_name?: string;
    sample_count?: number;
  };
}

export interface ExperimentalDbCounts {
  exists: boolean;
  file_size_bytes?: number;
  participants: number;
  sessions: number;
  embeddings: number;
  error?: string;
}

export interface ExperimentalStatusResponse {
  experimental_mode: boolean;
  isolated_from_v1: boolean;
  outside_cloud_sync: boolean;
  experimental_database_path: string;
  stable_v1_database_path: string;
  experimental: ExperimentalDbCounts;
  stable_v1: ExperimentalDbCounts;
  can_clone_from_v1: boolean;
}

export interface ExplorerColumnDescriptor {
  key: string;
  label: string;
  type: "numerical" | "categorical";
  default_visible: boolean;
}

export interface ExplorerDescriptiveStat {
  feature: string;
  count: number;
  missing: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  max: number | null;
  iqr: number | null;
}

export interface ExplorerOverview {
  participant_count: number;
  session_count: number;
  total_raw_samples: number;
  valid_sample_count: number;
  excluded_count: number;
  excluded_reasons: Record<string, number>;
  dataset_shape: [number, number];
  feature_count: number;
  numerical_features: string[];
  categorical_features: string[];
  numerical_count: number;
  categorical_count: number;
  missing_values: Record<string, number>;
  missing_total: number;
  duplicate_exact_count: number;
  duplicate_near_count: number;
  invalid_values: number;
  zero_variance_features: string[];
  class_distribution: Array<{
    participant_code: string;
    sample_count: number;
    session_count: number;
    share: number;
  }>;
}

export interface DatasetExplorerResponse {
  status: "ok" | "empty";
  overview: ExplorerOverview;
  available_filters: {
    participants: string[];
    sessions: string[];
    poses: string[];
  };
  columns: ExplorerColumnDescriptor[];
  rows: Array<Record<string, string | number | null>>;
  pagination: {
    page: number;
    page_size: number;
    total_filtered: number;
    total_pages: number;
  };
  descriptive_stats: ExplorerDescriptiveStat[];
  privacy_notice: string;
}
