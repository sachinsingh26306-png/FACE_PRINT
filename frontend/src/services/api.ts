import type {
  ComparisonResult,
  EnrollmentProgressPayload,
  HealthResponse,
  ModelsStatusResponse,
  ParticipantDetail,
  ParticipantSummary,
  SystemInfoResponse,
} from "@/types/api";
import type { UniverseNeighborsResponse, UniversePayload } from "@/types/universe";
import type {
  DatasetExplorerResponse,
  ExperimentalStatusResponse,
  GroupPhotoCompareResult,
} from "@/types/research";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code = "api_error") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function fetchJson<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers);
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let code = `http_${response.status}`;
    try {
      const payload = (await response.json()) as {
        error?: { code?: string; message?: string };
      };
      if (payload.error?.message) message = payload.error.message;
      if (payload.error?.code) code = payload.error.code;
    } catch {
      // Keep default HTTP message
    }
    throw new ApiError(message, response.status, code);
  }

  return (await response.json()) as T;
}

export function getWsUrl(path: string): string {
  if (API_BASE) {
    return API_BASE.replace(/^http/, "ws") + path;
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}`;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/api/health", { signal });
}

export function getSystemInfo(signal?: AbortSignal): Promise<SystemInfoResponse> {
  return fetchJson<SystemInfoResponse>("/api/system", { signal });
}

export function getModelsStatus(
  refresh = false,
  signal?: AbortSignal,
): Promise<ModelsStatusResponse> {
  const suffix = refresh ? "?refresh=true" : "";
  return fetchJson<ModelsStatusResponse>(`/api/models/status${suffix}`, { signal });
}

/* Participants */

export async function listParticipants(): Promise<ParticipantSummary[]> {
  const res = await fetchJson<{ participants: ParticipantSummary[]; count: number }>(
    "/api/participants",
  );
  return res.participants;
}

export function getParticipant(participantId: string): Promise<ParticipantDetail> {
  return fetchJson<ParticipantDetail>(`/api/participants/${participantId}`);
}

export function renameParticipant(
  participantId: string,
  displayName: string,
): Promise<ParticipantDetail> {
  return fetchJson<ParticipantDetail>(`/api/participants/${participantId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ display_name: displayName }),
  });
}

export function deleteParticipant(participantId: string): Promise<{
  deleted: boolean;
  deleted_sessions: number;
  deleted_embeddings: number;
}> {
  return fetchJson(`/api/participants/${participantId}`, { method: "DELETE" });
}

/* Guided Enrollment */

export function startEnrollment(payload: {
  display_name?: string;
  participant_id?: string;
  consent_given: boolean;
  consent_notes?: string;
}): Promise<EnrollmentProgressPayload> {
  return fetchJson<EnrollmentProgressPayload>("/api/enrollment/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function retryEnrollment(sessionId: string): Promise<EnrollmentProgressPayload> {
  return fetchJson<EnrollmentProgressPayload>(`/api/enrollment/${sessionId}/retry`, {
    method: "POST",
  });
}

export function cancelEnrollment(sessionId: string): Promise<{ cancelled: boolean }> {
  return fetchJson(`/api/enrollment/${sessionId}/cancel`, { method: "POST" });
}

export function saveEnrollment(sessionId: string): Promise<{
  status: string;
  session_id: string;
  participant: ParticipantDetail;
}> {
  return fetchJson(`/api/enrollment/${sessionId}/save`, { method: "POST" });
}

/* Comparison */

export function compareFaces(formData: FormData): Promise<ComparisonResult> {
  return fetchJson<ComparisonResult>("/api/compare", {
    method: "POST",
    body: formData,
  });
}

/* Phase 3 — Analytics */

export function getAnalyticsEndpoint<T = Record<string, unknown>>(path: string): Promise<T> {
  return fetchJson<T>(`/api/analytics/${path}`);
}

export function runFullAnalytics(): Promise<{
  status: string;
  dataset_hash: string;
  duration_ms: number;
}> {
  return fetchJson("/api/analytics/run", { method: "POST" });
}

export function getUniverseData(): Promise<UniversePayload> {
  return fetchJson<UniversePayload>("/api/analytics/universe");
}

export function getUniverseNeighbors(
  sampleId: string,
  k = 5,
): Promise<UniverseNeighborsResponse> {
  return fetchJson<UniverseNeighborsResponse>(
    `/api/analytics/universe/neighbors/${encodeURIComponent(sampleId)}?k=${k}`,
  );
}

/* Phase 6.1 — Group Photo Compare, Experimental DB & Dataset Explorer */

export function compareGroupPhoto(formData: FormData): Promise<GroupPhotoCompareResult> {
  return fetchJson<GroupPhotoCompareResult>("/api/compare/group", {
    method: "POST",
    body: formData,
  });
}

export function getExperimentalStatus(): Promise<ExperimentalStatusResponse> {
  return fetchJson<ExperimentalStatusResponse>("/api/database/experimental-status");
}

export function cloneV1Database(confirmConsent: boolean): Promise<{
  cloned: boolean;
  cloned_at: string;
  experimental_database_path: string;
  safety_backup: string | null;
  integrity_ok: boolean;
  counts: { participants: number; sessions: number; embeddings: number };
}> {
  return fetchJson("/api/database/clone-from-v1", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ confirm_consent: confirmConsent }),
  });
}

export function getDatasetExplorer(params: {
  search?: string;
  participant?: string;
  session?: string;
  pose?: string;
  sortBy?: string;
  sortDir?: "asc" | "desc";
  page?: number;
  pageSize?: number;
  statsColumns?: string[];
}): Promise<DatasetExplorerResponse> {
  const qs = new URLSearchParams();
  if (params.search) qs.set("search", params.search);
  if (params.participant && params.participant !== "all") qs.set("participant", params.participant);
  if (params.session && params.session !== "all") qs.set("session", params.session);
  if (params.pose && params.pose !== "all") qs.set("pose", params.pose);
  if (params.sortBy) qs.set("sort_by", params.sortBy);
  if (params.sortDir) qs.set("sort_dir", params.sortDir);
  if (params.page) qs.set("page", String(params.page));
  if (params.pageSize) qs.set("page_size", String(params.pageSize));
  if (params.statsColumns && params.statsColumns.length > 0) {
    qs.set("stats_columns", params.statsColumns.join(","));
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return fetchJson<DatasetExplorerResponse>(`/api/analytics/explorer${suffix}`);
}

/* Phase 6.2 — Research Lab Preprocessing, Pandas, EDA & Guided Experiments */

export function getResearchDiagnostics(params: {
  outlierFeature?: string;
  outlierMethod?: "iqr" | "zscore";
  outlierThreshold?: number;
} = {}): Promise<Record<string, unknown>> {
  const qs = new URLSearchParams();
  if (params.outlierFeature) qs.set("outlier_feature", params.outlierFeature);
  if (params.outlierMethod) qs.set("outlier_method", params.outlierMethod);
  if (params.outlierThreshold !== undefined) qs.set("outlier_threshold", String(params.outlierThreshold));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return fetchJson(`/api/research-lab/diagnostics${suffix}`);
}

export function previewPreprocessing(payload: {
  operations: Array<Record<string, unknown>>;
  preview_feature?: string;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/research-lab/preprocess/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function runPandasDemo(payload: {
  operation: string;
  columns?: string[];
  group_by?: string;
  value_col?: string;
  filter_pose?: string;
  sort_by?: string;
  sort_dir?: "asc" | "desc";
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/research-lab/pandas-demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getEdaExploration(params: {
  xFeature: string;
  yFeature?: string;
  groupBy: string;
  minQuality?: number | null;
}): Promise<Record<string, unknown>> {
  const qs = new URLSearchParams({
    x_feature: params.xFeature,
    group_by: params.groupBy,
  });
  if (params.yFeature) qs.set("y_feature", params.yFeature);
  if (params.minQuality !== null && params.minQuality !== undefined) {
    qs.set("min_quality", String(params.minQuality));
  }
  return fetchJson(`/api/research-lab/eda?${qs.toString()}`);
}

export function getResearchExperiments(): Promise<Record<string, unknown>> {
  return fetchJson("/api/research-lab/experiments");
}

/* Phase 6.3 — Feature Engineering & Dimensionality Reduction */

export function getFeatureExtraction(): Promise<Record<string, unknown>> {
  return fetchJson("/api/feature-lab/extraction");
}

export function runFeatureSelection(payload: {
  method: string;
  manual_features?: string[];
  variance_threshold?: number;
  correlation_threshold?: number;
  top_k?: number;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/feature-lab/selection", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getInteractionFeatures(): Promise<Record<string, unknown>> {
  return fetchJson("/api/feature-lab/interactions");
}

export function runDimensionalityReduction(payload: {
  algorithm: "pca" | "lda" | "svd" | "tsne";
  n_components: number;
  perplexity?: number;
  random_state?: number;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/feature-lab/reduce", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function compareDrAlgorithms(params: {
  nComponents?: number;
  perplexity?: number;
  randomState?: number;
} = {}): Promise<Record<string, unknown>> {
  const qs = new URLSearchParams();
  if (params.nComponents) qs.set("n_components", String(params.nComponents));
  if (params.perplexity) qs.set("perplexity", String(params.perplexity));
  if (params.randomState) qs.set("random_state", String(params.randomState));
  return fetchJson(`/api/feature-lab/compare?${qs.toString()}`);
}

export function getPipelineConfig(): Promise<Record<string, unknown>> {
  return fetchJson("/api/feature-lab/pipeline-config");
}

export function savePipelineConfig(payload: {
  feature_selection_method: string;
  preprocessing_method: string;
  dr_method: string;
  n_components: number;
  random_seed: number;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/feature-lab/pipeline-config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

/* Phase 6.4 — Model Lab */

export function getModelLabReadiness(): Promise<Record<string, unknown>> {
  return fetchJson("/api/model-lab/readiness");
}

export function trainClassificationModel(payload: {
  algorithm: string;
  params?: Record<string, unknown>;
  scaler: string;
  feature_selection: string;
  dr_method: string;
  n_components: number;
  strategy: string;
  random_seed: number;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/model-lab/train/classification", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function compareClassificationModelsApi(payload: {
  scaler: string;
  feature_selection: string;
  dr_method: string;
  n_components: number;
  strategy: string;
  random_seed: number;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/model-lab/compare/classification", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function trainRegressionModel(payload: {
  algorithm: string;
  alpha: number;
}): Promise<Record<string, unknown>> {
  return fetchJson("/api/model-lab/train/regression", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function compareRegressionModelsApi(alpha = 1.0): Promise<Record<string, unknown>> {
  return fetchJson(`/api/model-lab/compare/regression?alpha=${alpha}`);
}

export function predictExperimentalApi(formData: FormData): Promise<Record<string, unknown>> {
  return fetchJson("/api/model-lab/predict", {
    method: "POST",
    body: formData,
  });
}

export function getModelLabHistory(): Promise<{ history: Array<Record<string, unknown>> }> {
  return fetchJson("/api/model-lab/history");
}

/* Phase 6.5 — Visual Research Lab, Verification Threshold Explorer & Findings */

export function getEdaVisuals(): Promise<Record<string, unknown>> {
  return fetchJson("/api/research-lab/eda-visuals");
}

export function getResearchVerification(): Promise<Record<string, unknown>> {
  return fetchJson("/api/research-lab/verification");
}

export function getResearchFindings(): Promise<Record<string, unknown>> {
  return fetchJson("/api/research-lab/findings");
}
