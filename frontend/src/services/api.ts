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
