export type UniverseMode =
  | "identity"
  | "kmeans"
  | "dbscan"
  | "agglomerative"
  | "pose"
  | "quality"
  | "session";

export interface UniverseSample {
  sample_id: string;
  participant_code: string;
  session_code: string;
  pose_category: string;
  x: number;
  y: number;
  z: number | null;
  quality_score: number | null;
  detection_score: number | null;
  brightness: number | null;
  contrast: number | null;
  sharpness: number | null;
  face_ratio: number | null;
  yaw: number | null;
  pitch: number | null;
  roll: number | null;
  cosine_to_centroid_128d: number;
  l2_to_centroid_128d: number;
  captured_at: string | null;
}

export interface ClusterSweepMetric {
  k?: number;
  eps?: number;
  inertia?: number;
  min_samples?: number;
  n_clusters: number;
  noise_count: number;
  silhouette: number | null;
  davies_bouldin: number | null;
  ari: number | null;
  nmi: number | null;
}

export interface UniverseClusters {
  available: boolean;
  reason?: string;
  kmeans: {
    available: boolean;
    k_values: number[];
    default_k: number | null;
    metrics_by_k: Record<string, ClusterSweepMetric>;
    assignments_by_k: Record<string, Record<string, number>>;
  };
  dbscan: {
    available: boolean;
    eps_values: number[];
    default_eps: string | null;
    min_samples: number | null;
    metrics_by_eps: Record<string, ClusterSweepMetric>;
    assignments_by_eps: Record<string, Record<string, number>>;
  };
  agglomerative: {
    available: boolean;
    k_values: number[];
    default_k: number | null;
    metrics_by_k: Record<string, ClusterSweepMetric>;
    assignments_by_k: Record<string, Record<string, number>>;
  };
}

export interface UniversePayload {
  status: "ok" | "insufficient_data" | "error";
  message?: string;
  summary: {
    dataset_hash: string;
    total_participants: number;
    participants_with_valid_samples: number;
    total_sessions: number;
    total_valid_samples: number;
    excluded_samples: number;
  };
  pca: {
    input_dim: number;
    total_components: number;
    has_2d: boolean;
    has_3d: boolean;
    variance_pc1: number;
    variance_pc2: number | null;
    variance_pc3: number | null;
    variance_2d: number;
    variance_3d: number | null;
    components_for_90_pct: number;
    components_for_95_pct: number;
  } | null;
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
    center: [number, number, number];
    radius: number;
  } | null;
  samples: UniverseSample[];
  facets: {
    participants: { code: string; count: number }[];
    sessions: { code: string; participant_code: string; count: number }[];
    poses: { pose: string; count: number }[];
    quality_range: { min: number; max: number } | null;
  };
  clusters: UniverseClusters;
}

export interface UniverseNeighborItem {
  sample_id: string;
  participant_code: string;
  same_participant: boolean;
  session_code: string;
  pose_category: string;
  cosine_similarity_128d: number;
  euclidean_distance_128d: number;
  projected_distance: number;
  projected_dims: number;
}

export interface UniverseNeighborsResponse {
  sample_id: string;
  participant_code: string;
  k: number;
  ranking_space: string;
  neighbors: UniverseNeighborItem[];
  note: string;
}

export interface UniverseFilters {
  participants: string[]; // empty = all
  sessions: string[]; // empty = all
  poses: string[]; // empty = all
  minQuality: number; // 0..1
  clusters: string[]; // empty = all (stringified cluster id e.g. "0", "1", "-1")
  showNoise: boolean;
}

export interface ProjectedCentroid {
  key: string;
  label: string;
  color: string;
  x: number;
  y: number;
  z: number;
  count: number;
}
