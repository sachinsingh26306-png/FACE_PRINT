import type { UniverseMode, UniversePayload, UniverseSample } from "@/types/universe";

/**
 * Approved Faceprint categorical scientific palette.
 * Stable across rerenders, filters, and refreshes.
 */
export const CATEGORICAL_PALETTE_LIGHT = [
  "#3564D8", // Blue
  "#128477", // Teal
  "#8255D8", // Violet
  "#C66A24", // Orange
  "#C64975", // Rose
  "#5357B7", // Indigo
  "#1E7E9C", // Cyan-slate
  "#6D822A", // Olive
  "#B5841A", // Amber
  "#9B4A8B", // Plum
] as const;

export const CATEGORICAL_PALETTE_DARK = [
  "#6B94F5",
  "#34B5A5",
  "#A582EC",
  "#E58F4B",
  "#E06F96",
  "#7D82E0",
  "#4AA9C9",
  "#9BB250",
  "#DBAC42",
  "#C474B4",
] as const;

export const NOISE_COLOR_LIGHT = "#8C95A3";
export const NOISE_COLOR_DARK = "#6E7682";

const POSE_COLOR_INDEX: Record<string, number> = {
  front: 0,
  left: 1,
  right: 2,
  up: 3,
  down: 4,
};

export function getPalette(isDark: boolean): readonly string[] {
  return isDark ? CATEGORICAL_PALETTE_DARK : CATEGORICAL_PALETTE_LIGHT;
}

export function getNoiseColor(isDark: boolean): string {
  return isDark ? NOISE_COLOR_DARK : NOISE_COLOR_LIGHT;
}

/** Accessible continuous scientific ramp (cool slate-indigo -> teal -> warm amber) */
export function getQualityColor(value: number | null, minQ: number, maxQ: number, isDark: boolean): string {
  if (value === null || !Number.isFinite(value)) return getNoiseColor(isDark);
  const span = Math.max(0.05, maxQ - minQ);
  const t = Math.max(0, Math.min(1, (value - minQ) / span));

  const stops: [number, number, number][] = isDark
    ? [
        [72, 66, 138], // Low
        [45, 148, 146], // Mid
        [235, 192, 74], // High
      ]
    : [
        [63, 56, 130], // Low
        [18, 132, 119], // Mid
        [204, 134, 24], // High
      ];

  const scaled = t * (stops.length - 1);
  const lo = Math.floor(scaled);
  const hi = Math.min(stops.length - 1, lo + 1);
  const f = scaled - lo;
  const r = Math.round(stops[lo][0] + (stops[hi][0] - stops[lo][0]) * f);
  const g = Math.round(stops[lo][1] + (stops[hi][1] - stops[lo][1]) * f);
  const b = Math.round(stops[lo][2] + (stops[hi][2] - stops[lo][2]) * f);
  return `rgb(${r}, ${g}, ${b})`;
}

export function getClusterAssignment(
  payload: UniversePayload,
  mode: UniverseMode,
  sampleId: string,
  selectedK: number,
  selectedEps: string,
): number | null {
  if (!payload.clusters.available) return null;
  if (mode === "kmeans") {
    const map = payload.clusters.kmeans.assignments_by_k[String(selectedK)];
    return map && sampleId in map ? map[sampleId] : null;
  }
  if (mode === "dbscan") {
    const map = payload.clusters.dbscan.assignments_by_eps[selectedEps];
    return map && sampleId in map ? map[sampleId] : null;
  }
  if (mode === "agglomerative") {
    const map = payload.clusters.agglomerative.assignments_by_k[String(selectedK)];
    return map && sampleId in map ? map[sampleId] : null;
  }
  return null;
}

export function getSampleGroupKey(
  sample: UniverseSample,
  payload: UniversePayload,
  mode: UniverseMode,
  selectedK: number,
  selectedEps: string,
): string {
  switch (mode) {
    case "identity":
      return sample.participant_code;
    case "session":
      return sample.session_code;
    case "pose":
      return sample.pose_category;
    case "quality":
      return "quality";
    case "kmeans":
    case "dbscan":
    case "agglomerative": {
      const cid = getClusterAssignment(payload, mode, sample.sample_id, selectedK, selectedEps);
      return cid === null ? "unassigned" : String(cid);
    }
  }
}

export function getGroupLabel(mode: UniverseMode, key: string): string {
  if (mode === "identity") return key;
  if (mode === "session") return key;
  if (mode === "pose") return key.charAt(0).toUpperCase() + key.slice(1);
  if (key === "-1") return "Noise";
  if (key === "unassigned") return "Unassigned";
  return `Cluster ${Number(key) + 1}`;
}

export function getSampleColor(
  sample: UniverseSample,
  payload: UniversePayload,
  mode: UniverseMode,
  selectedK: number,
  selectedEps: string,
  isDark: boolean,
  participantOrder: Map<string, number>,
  sessionOrder: Map<string, number>,
): string {
  const palette = getPalette(isDark);
  const noise = getNoiseColor(isDark);

  if (mode === "identity") {
    const idx = participantOrder.get(sample.participant_code) ?? 0;
    return palette[idx % palette.length];
  }
  if (mode === "session") {
    const idx = sessionOrder.get(sample.session_code) ?? 0;
    return palette[idx % palette.length];
  }
  if (mode === "pose") {
    const idx = POSE_COLOR_INDEX[sample.pose_category] ?? 5;
    return palette[idx % palette.length];
  }
  if (mode === "quality") {
    const qRange = payload.facets.quality_range;
    return getQualityColor(sample.quality_score, qRange?.min ?? 0.4, qRange?.max ?? 1.0, isDark);
  }
  const cid = getClusterAssignment(payload, mode, sample.sample_id, selectedK, selectedEps);
  if (cid === null || cid < 0) return noise;
  return palette[cid % palette.length];
}
