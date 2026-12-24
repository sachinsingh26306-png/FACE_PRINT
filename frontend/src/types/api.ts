export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  phase: number;
  environment: string;
  database_connected: boolean;
  models_ready: boolean;
  storage_outside_cloud_sync?: boolean;
  uptime_seconds: number;
  timestamp: string;
  request_id: string;
}

export interface OperatingSystemInfo {
  system: string;
  release: string;
  version: string;
  architecture: string;
  machine: string;
}

export interface HardwareInfo {
  cpu_model: string | NoneOrString;
  physical_cores: number | null;
  logical_cores: number | null;
  ram_total_gb: number | null;
  ram_available_gb: number | null;
  ram_used_percent: number | null;
  disk_total_gb: number | null;
  disk_free_gb: number | null;
  gpu_name: string | null;
  inference_mode: "cpu";
}

type NoneOrString = string | null;

export interface DependencyStatus {
  name: string;
  import_name: string;
  installed: boolean;
  version: string | null;
  note: string | null;
}

export interface DatabaseSummary {
  engine: string;
  path: string;
  outside_cloud_sync?: boolean;
  migration_status?: string;
  connected: boolean;
  schema_version: string | null;
  file_size_bytes: number | null;
  tables: Record<string, number>;
  planned_tables: string[];
}

export interface SystemInfoResponse {
  app_name: string;
  app_version: string;
  phase: number;
  python_version: string;
  python_executable_in_venv: boolean;
  local_processing_only: boolean;
  os: OperatingSystemInfo;
  hardware: HardwareInfo;
  dependencies: DependencyStatus[];
  database: DatabaseSummary;
  timestamp: string;
}

export interface ModelIntegrityCheck {
  exists: boolean;
  is_binary_size_valid: boolean;
  not_lfs_pointer: boolean;
  not_html_response: boolean;
  checksum_matches_manifest: boolean | null;
}

export interface ModelStatusItem {
  key: string;
  display_name: string;
  role: string;
  filename: string;
  relative_path: string;
  source_url: string;
  source_repo: string;
  license: string;
  min_expected_bytes: number;
  file_size_bytes: number | null;
  sha256: string | null;
  integrity: ModelIntegrityCheck;
  opencv_load_status: "loaded" | "missing" | "invalid" | "error";
  opencv_error: string | null;
  ready: boolean;
}

export interface ModelsStatusResponse {
  all_ready: boolean;
  opencv_version: string | null;
  models_directory: string;
  manifest_present: boolean;
  models: ModelStatusItem[];
  checked_at: string;
}

/* Phase 2 — Vision, Enrollment, Participants, Recognition, Comparison */

export interface FaceBBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface FaceDetectionItem {
  bbox: FaceBBox;
  confidence: number;
  keypoints: [number, number][];
  is_cropped: boolean;
  height_ratio: number;
  center_offset: [number, number];
}

export interface HeadPoseAngles {
  yaw: number;
  pitch: number;
  roll: number;
  source?: string;
}

export interface LandmarkPayload {
  backend: "mediapipe" | "yunet_fallback";
  landmark_count: number;
  contours: Record<string, [number, number][]>;
  pose: HeadPoseAngles | null;
  has_matrix: boolean;
}

export interface QualityPayload {
  brightness: number;
  contrast: number;
  sharpness: number;
  blur_score: number;
  face_ratio: number;
  center_offset_x: number;
  center_offset_y: number;
  detection_confidence: number;
  is_cropped: boolean;
  overall_score: number;
  accepted?: boolean;
  issues?: string[];
  primary_message?: string | null;
}

export type PoseCategory = "front" | "left" | "right" | "up" | "down";

export type EnrollmentStateName =
  | "IDLE"
  | "CONSENT_REQUIRED"
  | "CAMERA_INITIALIZING"
  | "FACE_POSITIONING"
  | "CALIBRATING"
  | "CAPTURING_FRONT"
  | "CAPTURING_LEFT"
  | "CAPTURING_RIGHT"
  | "CAPTURING_UP"
  | "CAPTURING_DOWN"
  | "VALIDATING"
  | "SAVING"
  | "COMPLETED"
  | "CANCELLED"
  | "ERROR";

export interface EnrollmentProgressPayload {
  session_id: string;
  state: EnrollmentStateName;
  active_pose: PoseCategory | null;
  pose_counts: Record<PoseCategory, number>;
  pose_targets: Record<PoseCategory, number>;
  accepted_count: number;
  rejected_count: number;
  total_target: number;
  progress_ratio: number;
  calibrated: boolean;
  landmark_backend: string;
  ready_to_save: boolean;
  display_name?: string;
  participant_id?: string | null;
}

export interface EnrollmentFrameMessage extends EnrollmentProgressPayload {
  sample_accepted: boolean;
  instruction: string;
  quality: QualityPayload | null;
  pose: {
    raw: HeadPoseAngles;
    relative: HeadPoseAngles;
  } | null;
  faces: FaceDetectionItem[];
  landmarks: LandmarkPayload | null;
  latency_ms: number;
  error?: string;
  code?: string;
}

export interface MatchPayload {
  status: "matched" | "unknown" | "ambiguous" | "empty_database" | "stabilizing";
  participant_id: string | null;
  display_name: string | null;
  similarity: number | null;
  second_best_similarity: number | null;
  threshold_used: number;
  reason: string;
  threshold_is_provisional: boolean;
}

export interface RecognitionFrameMessage {
  status: string;
  message: string;
  faces: FaceDetectionItem[];
  landmarks: LandmarkPayload | null;
  quality?: QualityPayload;
  match: MatchPayload | null;
  enrolled_count?: number;
  latency_ms: number;
  error?: string;
}

export interface EnrollmentSessionSummary {
  id: string;
  participant_id: string;
  status: string;
  pose_targets: Record<string, number>;
  pose_counts: Record<string, number>;
  accepted_count: number;
  rejected_count: number;
  landmark_backend: string;
  started_at: string;
  completed_at: string | null;
}

export interface ParticipantSummary {
  id: string;
  display_name: string;
  consent_given: boolean;
  consent_recorded_at: string | null;
  sample_count: number;
  session_count: number;
  pose_coverage: Record<PoseCategory, number>;
  has_representative_embedding: boolean;
  model_version: string | null;
  created_at: string;
  updated_at: string;
}

export interface ParticipantDetail extends ParticipantSummary {
  average_quality_score: number | null;
  sessions: EnrollmentSessionSummary[];
}

export interface CompareInputMeta {
  source: "image" | "participant";
  label: string;
  participant_id?: string;
  display_name?: string;
  sample_count?: number;
  face: FaceDetectionItem | null;
  landmarks: LandmarkPayload | null;
  frame_size?: [number, number];
}

export interface ComparisonResult {
  cosine_similarity: number;
  euclidean_distance: number;
  assessment: "match" | "uncertain" | "no_match";
  assessment_label: string;
  explanation: string;
  thresholds: {
    match: number;
    uncertain_low: number;
    provisional: boolean;
  };
  input_a: CompareInputMeta;
  input_b: CompareInputMeta;
  latency_ms: number;
  model_version: string;
  note: string;
}
