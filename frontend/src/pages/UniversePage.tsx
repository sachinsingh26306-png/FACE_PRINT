import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Axis3D,
  Diamond,
  Filter,
  HelpCircle,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
} from "lucide-react";
import { useTheme } from "@/context/ThemeContext";
import { EducationPanel } from "@/features/universe/EducationPanel";
import { SampleInspector } from "@/features/universe/SampleInspector";
import { UniverseCanvas2D } from "@/features/universe/UniverseCanvas2D";
import type { CameraTargetRequest, RenderableSample } from "@/features/universe/UniverseCanvas3D";
import {
  getClusterAssignment,
  getGroupLabel,
  getNoiseColor,
  getPalette,
  getSampleColor,
  getSampleGroupKey,
} from "@/features/universe/colorScale";
import { getUniverseData, getUniverseNeighbors } from "@/services/api";
import type {
  ProjectedCentroid,
  UniverseFilters,
  UniverseMode,
  UniverseNeighborsResponse,
  UniversePayload,
  UniverseSample,
} from "@/types/universe";

const UniverseCanvas3D = lazy(() => import("@/features/universe/UniverseCanvas3D"));

const MODE_OPTIONS: { id: UniverseMode; label: string }[] = [
  { id: "identity", label: "Identity" },
  { id: "kmeans", label: "K-Means" },
  { id: "dbscan", label: "DBSCAN" },
  { id: "agglomerative", label: "Hierarchical" },
  { id: "pose", label: "Head pose" },
  { id: "quality", label: "Quality" },
  { id: "session", label: "Session" },
];

const EMPTY_FILTERS: UniverseFilters = {
  participants: [],
  sessions: [],
  poses: [],
  minQuality: 0,
  clusters: [],
  showNoise: true,
};

function hasActiveFilters(f: UniverseFilters): boolean {
  return (
    f.participants.length > 0 ||
    f.sessions.length > 0 ||
    f.poses.length > 0 ||
    f.minQuality > 0 ||
    f.clusters.length > 0 ||
    !f.showNoise
  );
}

export function UniversePage() {
  const { resolved } = useTheme();
  const isDark = resolved === "dark";
  const stageRef = useRef<HTMLDivElement | null>(null);

  const [payload, setPayload] = useState<UniversePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [mode, setMode] = useState<UniverseMode>("identity");
  const [dimMode, setDimMode] = useState<"3d" | "2d">("3d");
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  const [selectedK, setSelectedK] = useState<number>(3);
  const [selectedEps, setSelectedEps] = useState<string>("0.25");

  const [filters, setFilters] = useState<UniverseFilters>(EMPTY_FILTERS);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [showCentroids, setShowCentroids] = useState(false);
  const [showCentroidLines, setShowCentroidLines] = useState(false);
  const [showAxes, setShowAxes] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);
  const [showEducation, setShowEducation] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [selectedGroupKey, setSelectedGroupKey] = useState<string | null>(null);
  const [hoveredSampleId, setHoveredSampleId] = useState<string | null>(null);

  const [neighbors, setNeighbors] = useState<UniverseNeighborsResponse | null>(null);
  const [neighborsLoading, setNeighborsLoading] = useState(false);
  const [showNeighborLines, setShowNeighborLines] = useState(true);

  const [cameraRequest, setCameraRequest] = useState<CameraTargetRequest | null>(null);
  const [reset2dNonce, setReset2dNonce] = useState(0);

  // Fetch consolidated dataset once on mount
  const fetchUniverse = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getUniverseData();
      setPayload(data);
      if (data.pca && !data.pca.has_3d) {
        setDimMode("2d");
      }
      if (data.clusters.kmeans.default_k) {
        setSelectedK(data.clusters.kmeans.default_k);
      }
      if (data.clusters.dbscan.default_eps) {
        setSelectedEps(data.clusters.dbscan.default_eps);
      }
      // Clear selection if previously selected sample no longer exists (e.g. deleted participant)
      setSelectedSampleId((prev) =>
        prev && data.samples.some((s) => s.sample_id === prev) ? prev : null,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load Face Universe.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchUniverse();
  }, [fetchUniverse]);

  // Keep fullscreen state synchronized with Escape key
  useEffect(() => {
    const onFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFs);
    return () => document.removeEventListener("fullscreenchange", onFs);
  }, []);

  // Stable order maps so colors never shuffle across filters/rerenders
  const participantOrder = useMemo(() => {
    const m = new Map<string, number>();
    payload?.facets.participants.forEach((p, i) => m.set(p.code, i));
    return m;
  }, [payload]);

  const sessionOrder = useMemo(() => {
    const m = new Map<string, number>();
    payload?.facets.sessions.forEach((s, i) => m.set(s.code, i));
    return m;
  }, [payload]);

  // Keep valid K synchronized when toggling between K-Means & Hierarchical
  useEffect(() => {
    if (!payload?.clusters.available) return;
    if (mode === "kmeans" && !payload.clusters.kmeans.k_values.includes(selectedK)) {
      if (payload.clusters.kmeans.default_k) setSelectedK(payload.clusters.kmeans.default_k);
    } else if (
      mode === "agglomerative" &&
      !payload.clusters.agglomerative.k_values.includes(selectedK)
    ) {
      if (payload.clusters.agglomerative.default_k) {
        setSelectedK(payload.clusters.agglomerative.default_k);
      }
    }
  }, [mode, payload, selectedK]);

  // Isotropic uniform coordinate mapping (NEVER stretches individual PCA axes)
  const toScenePos = useCallback(
    (s: UniverseSample): [number, number, number] => {
      if (!payload?.bounds) return [0, 0, 0];
      const [cx, cy, cz] = payload.bounds.center;
      const scale = 2.75 / Math.max(1e-5, payload.bounds.radius);
      const zVal = dimMode === "3d" && s.z !== null ? (s.z - cz) * scale : 0;
      return [(s.x - cx) * scale, (s.y - cy) * scale, zVal];
    },
    [dimMode, payload?.bounds],
  );

  const getGroup = useCallback(
    (sample: UniverseSample): string => {
      if (!payload) return sample.participant_code;
      return getSampleGroupKey(sample, payload, mode, selectedK, selectedEps);
    },
    [mode, payload, selectedEps, selectedK],
  );

  // Filter samples instantaneously in memory (zero PCA recomputation)
  const visibleSamples = useMemo(() => {
    if (!payload) return [];
    const isClusterMode =
      mode === "kmeans" || mode === "dbscan" || mode === "agglomerative";

    return payload.samples.filter((s) => {
      if (filters.participants.length > 0 && !filters.participants.includes(s.participant_code)) {
        return false;
      }
      if (filters.sessions.length > 0 && !filters.sessions.includes(s.session_code)) {
        return false;
      }
      if (filters.poses.length > 0 && !filters.poses.includes(s.pose_category)) {
        return false;
      }
      if (filters.minQuality > 0 && (s.quality_score ?? 0) < filters.minQuality) {
        return false;
      }
      if (isClusterMode) {
        const cid = getClusterAssignment(payload, mode, s.sample_id, selectedK, selectedEps);
        if (!filters.showNoise && cid === -1) return false;
        if (filters.clusters.length > 0 && !filters.clusters.includes(String(cid ?? "unassigned"))) {
          return false;
        }
      }
      return true;
    });
  }, [filters, mode, payload, selectedEps, selectedK]);

  const neighborIdSet = useMemo(() => {
    const set = new Set<string>();
    if (neighbors && neighbors.sample_id === selectedSampleId) {
      neighbors.neighbors.forEach((n) => set.add(n.sample_id));
    }
    return set;
  }, [neighbors, selectedSampleId]);

  const renderItems: RenderableSample[] = useMemo(() => {
    if (!payload) return [];
    const hasActiveNeighborhood = neighborIdSet.size > 0 && selectedSampleId !== null;
    return visibleSamples.map((sample) => {
      const groupKey = getGroup(sample);
      const isSelected = sample.sample_id === selectedSampleId;
      const isNeighbor = neighborIdSet.has(sample.sample_id);
      const dimmed =
        (selectedGroupKey !== null && groupKey !== selectedGroupKey) ||
        (hasActiveNeighborhood && !isSelected && !isNeighbor);
      return {
        sample,
        position: toScenePos(sample),
        color: getSampleColor(
          sample,
          payload,
          mode,
          selectedK,
          selectedEps,
          isDark,
          participantOrder,
          sessionOrder,
        ),
        dimmed,
        isNeighbor,
        isSelected,
        isHovered: sample.sample_id === hoveredSampleId,
      };
    });
  }, [
    getGroup,
    hoveredSampleId,
    isDark,
    mode,
    neighborIdSet,
    participantOrder,
    payload,
    selectedEps,
    selectedGroupKey,
    selectedK,
    selectedSampleId,
    sessionOrder,
    toScenePos,
    visibleSamples,
  ]);

  // Projected centroids computed from visible group coordinates
  const centroids: Array<ProjectedCentroid & { scenePos: [number, number, number] }> = useMemo(() => {
    if (!payload || mode === "quality") return [];
    const palette = getPalette(isDark);
    const groups = new Map<string, { sum: [number, number, number]; count: number; color: string }>();

    for (const item of renderItems) {
      const key = getGroup(item.sample);
      if (key === "-1") continue; // Do not render a centroid for DBSCAN noise
      let entry = groups.get(key);
      if (!entry) {
        entry = { sum: [0, 0, 0], count: 0, color: item.color || palette[0] };
        groups.set(key, entry);
      }
      entry.sum[0] += item.position[0];
      entry.sum[1] += item.position[1];
      entry.sum[2] += item.position[2];
      entry.count += 1;
    }

    return Array.from(groups.entries()).map(([key, g]) => {
      const sx = g.sum[0] / g.count;
      const sy = g.sum[1] / g.count;
      const sz = g.sum[2] / g.count;
      return {
        key,
        label: getGroupLabel(mode, key),
        color: g.color,
        x: sx,
        y: sy,
        z: sz,
        count: g.count,
        scenePos: [sx, sy, sz] as [number, number, number],
      };
    });
  }, [getGroup, isDark, mode, payload, renderItems]);

  // Legend entries with live sample counts
  const legendEntries = useMemo(() => {
    if (!payload || mode === "quality") return [];
    const counts = new Map<string, { count: number; color: string }>();
    for (const item of renderItems) {
      const key = getGroup(item.sample);
      const curr = counts.get(key);
      if (curr) curr.count += 1;
      else counts.set(key, { count: 1, color: key === "-1" ? getNoiseColor(isDark) : item.color });
    }
    return Array.from(counts.entries())
      .sort(([a], [b]) => {
        if (a === "-1") return 1;
        if (b === "-1") return -1;
        return a.localeCompare(b, undefined, { numeric: true });
      })
      .map(([key, val]) => ({
        key,
        label: getGroupLabel(mode, key),
        count: val.count,
        color: val.color,
      }));
  }, [getGroup, isDark, mode, payload, renderItems]);

  const activeClusterMetrics = useMemo(() => {
    if (!payload?.clusters.available) return null;
    if (mode === "kmeans") return payload.clusters.kmeans.metrics_by_k[String(selectedK)] ?? null;
    if (mode === "dbscan") return payload.clusters.dbscan.metrics_by_eps[selectedEps] ?? null;
    if (mode === "agglomerative") {
      return payload.clusters.agglomerative.metrics_by_k[String(selectedK)] ?? null;
    }
    return null;
  }, [mode, payload, selectedEps, selectedK]);

  const selectedSample = useMemo(
    () => (selectedSampleId && payload ? payload.samples.find((s) => s.sample_id === selectedSampleId) ?? null : null),
    [payload, selectedSampleId],
  );

  const hoveredSample = useMemo(
    () => (hoveredSampleId && payload ? payload.samples.find((s) => s.sample_id === hoveredSampleId) ?? null : null),
    [hoveredSampleId, payload],
  );

  const triggerCameraReset = () => {
    setSelectedGroupKey(null);
    setCameraRequest({ position: [3.4, 2.35, 3.75], target: [0, 0, 0], nonce: Date.now() });
    setReset2dNonce((n) => n + 1);
  };

  const focusSample = (sample: UniverseSample) => {
    const [x, y, z] = toScenePos(sample);
    setCameraRequest({
      position: [x + 1.6, y + 1.0, z + 1.8],
      target: [x, y, z],
      nonce: Date.now(),
    });
  };

  const focusGroup = (groupKey: string) => {
    const next = selectedGroupKey === groupKey ? null : groupKey;
    setSelectedGroupKey(next);
    setSelectedSampleId(null);
    setNeighbors(null);
    if (!next) {
      triggerCameraReset();
      return;
    }
    const members = renderItems.filter((i) => getGroup(i.sample) === next);
    if (members.length === 0) return;
    const avg = members.reduce(
      (acc, i) => [acc[0] + i.position[0], acc[1] + i.position[1], acc[2] + i.position[2]],
      [0, 0, 0],
    );
    const cx = avg[0] / members.length;
    const cy = avg[1] / members.length;
    const cz = avg[2] / members.length;
    setCameraRequest({
      position: [cx + 2.8, cy + 1.9, cz + 3.1],
      target: [cx, cy, cz],
      nonce: Date.now(),
    });
  };

  const handleFindNeighbors = async (sampleId: string) => {
    setNeighborsLoading(true);
    try {
      const res = await getUniverseNeighbors(sampleId, 5);
      setNeighbors(res);
      setShowNeighborLines(true);
    } catch {
      setNeighbors(null);
    } finally {
      setNeighborsLoading(false);
    }
  };

  const toggleFullscreen = async () => {
    if (!stageRef.current) return;
    try {
      if (!document.fullscreenElement) {
        await stageRef.current.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // Ignore fullscreen denial
    }
  };

  const clearSelection = () => {
    setSelectedSampleId(null);
    setSelectedGroupKey(null);
    setNeighbors(null);
  };

  const toggleFilterItem = (
    key: "participants" | "sessions" | "poses" | "clusters",
    value: string,
  ) => {
    setFilters((prev) => {
      const curr = prev[key];
      const next = curr.includes(value) ? curr.filter((v) => v !== value) : [...curr, value];
      return { ...prev, [key]: next };
    });
  };

  const activeDim = dimMode === "3d" && payload?.pca?.has_3d && !webglUnavailable ? "3d" : "2d";
  const variancePct = payload?.pca
    ? activeDim === "3d" && payload.pca.variance_3d != null
      ? `${(payload.pca.variance_3d * 100).toFixed(1)}%`
      : `${(payload.pca.variance_2d * 100).toFixed(1)}%`
    : "—";

  // Loading state
  if (loading) {
    return (
      <div className="mx-auto flex w-full max-w-[1280px] flex-1 items-center justify-center px-5 py-16">
        <p className="text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
          Loading Face Universe...
        </p>
      </div>
    );
  }

  // Error / backend unavailable state
  if (error || !payload) {
    return (
      <div className="mx-auto flex w-full max-w-[560px] flex-1 flex-col items-center justify-center px-5 py-16 text-center">
        <h1 className="text-[28px] font-semibold tracking-[-0.02em]" style={{ color: "var(--fp-text)" }}>
          Face Universe
        </h1>
        <p className="mt-2 text-[15px]" style={{ color: "var(--fp-text-secondary)" }}>
          {error ?? "Unable to reach the local Faceprint service."}
        </p>
        <button
          type="button"
          onClick={() => void fetchUniverse()}
          className="mt-6 h-11 rounded-[12px] px-5 text-[14px] font-medium"
          style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
        >
          Retry
        </button>
      </div>
    );
  }

  // Empty / insufficient data state
  if (payload.status !== "ok") {
    return (
      <div className="mx-auto flex w-full max-w-[580px] flex-1 flex-col items-center justify-center px-5 py-16 text-center">
        <h1 className="text-[30px] font-semibold tracking-[-0.025em]" style={{ color: "var(--fp-text)" }}>
          Face Universe
        </h1>
        <p className="mt-3 text-[15px] leading-relaxed" style={{ color: "var(--fp-text-secondary)" }}>
          {payload.message ?? "Add facial samples to explore how they group in space."}
        </p>
        <Link
          to="/scanner"
          className="mt-7 inline-flex h-12 items-center rounded-[14px] px-6 text-[15px] font-medium transition-opacity hover:opacity-90"
          style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
        >
          Add your face
        </Link>
      </div>
    );
  }

  const isClusterMode = mode === "kmeans" || mode === "dbscan" || mode === "agglomerative";
  const clusterParamValues =
    mode === "kmeans"
      ? payload.clusters.kmeans.k_values
      : mode === "agglomerative"
        ? payload.clusters.agglomerative.k_values
        : [];

  return (
    <div
      ref={stageRef}
      className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col gap-3 px-4 py-5 sm:px-6 lg:h-[calc(100vh-64px)] lg:overflow-hidden"
      style={{ backgroundColor: "var(--fp-bg)" }}
    >
      {/* Compact top header & real dataset summary */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1
            className="text-[24px] font-semibold tracking-[-0.02em] sm:text-[26px]"
            style={{ color: "var(--fp-text)" }}
          >
            Face Universe
          </h1>
          <p className="mt-0.5 text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
            Explore how your facial samples are grouped in three-dimensional space.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
          <span>
            <strong className="font-medium tabular-nums" style={{ color: "var(--fp-text)" }}>
              {payload.summary.participants_with_valid_samples}
            </strong>{" "}
            participants
          </span>
          <span>
            <strong className="font-medium tabular-nums" style={{ color: "var(--fp-text)" }}>
              {visibleSamples.length}
            </strong>
            {visibleSamples.length !== payload.summary.total_valid_samples
              ? ` / ${payload.summary.total_valid_samples}`
              : ""}{" "}
            samples
          </span>
          <span>
            <strong className="font-medium tabular-nums" style={{ color: "var(--fp-text)" }}>
              {variancePct}
            </strong>{" "}
            variance ({activeDim.toUpperCase()})
          </span>
          <button
            type="button"
            onClick={() => setShowEducation(true)}
            className="inline-flex items-center gap-1.5 text-[13px] font-medium transition-opacity hover:opacity-80"
            style={{ color: "var(--fp-accent)" }}
          >
            <HelpCircle className="h-4 w-4" />
            How does this work?
          </button>
        </div>
      </div>

      {/* Compact single-row toolbar */}
      <div className="relative flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          {/* Visualization mode selector */}
          <select
            aria-label="Visualization mode"
            value={mode}
            onChange={(e) => {
              const next = e.target.value as UniverseMode;
              setMode(next);
              setSelectedGroupKey(null);
              setFilters((prev) => ({ ...prev, clusters: [] }));
            }}
            className="h-9 rounded-[10px] px-3 text-[13px] font-medium outline-none"
            style={{
              backgroundColor: "var(--fp-surface)",
              color: "var(--fp-text)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            {MODE_OPTIONS.map((opt) => (
              <option
                key={opt.id}
                value={opt.id}
                disabled={
                  (opt.id === "kmeans" || opt.id === "dbscan" || opt.id === "agglomerative") &&
                  !payload.clusters.available
                }
              >
                Color: {opt.label}
              </option>
            ))}
          </select>

          {/* K selector for K-Means & Hierarchical */}
          {(mode === "kmeans" || mode === "agglomerative") && clusterParamValues.length > 0 && (
            <select
              aria-label="Number of clusters"
              value={selectedK}
              onChange={(e) => {
                setSelectedK(Number(e.target.value));
                setSelectedGroupKey(null);
              }}
              className="h-9 rounded-[10px] px-2.5 text-[13px] outline-none"
              style={{
                backgroundColor: "var(--fp-surface)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              {clusterParamValues.map((k) => (
                <option key={k} value={k}>
                  K = {k}
                </option>
              ))}
            </select>
          )}

          {/* Epsilon selector for DBSCAN */}
          {mode === "dbscan" && payload.clusters.dbscan.eps_values.length > 0 && (
            <select
              aria-label="DBSCAN epsilon"
              value={selectedEps}
              onChange={(e) => {
                setSelectedEps(e.target.value);
                setSelectedGroupKey(null);
              }}
              className="h-9 rounded-[10px] px-2.5 text-[13px] outline-none"
              style={{
                backgroundColor: "var(--fp-surface)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              {payload.clusters.dbscan.eps_values.map((eps) => {
                const key = eps.toFixed(2);
                return (
                  <option key={key} value={key}>
                    eps = {key}
                  </option>
                );
              })}
            </select>
          )}

          {/* 2D / 3D segmented toggle */}
          <div
            className="inline-flex h-9 items-center rounded-[10px] p-0.5"
            style={{
              backgroundColor: "var(--fp-surface-muted)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            {(["2d", "3d"] as const).map((d) => {
              const disabled = d === "3d" && (!payload.pca?.has_3d || webglUnavailable);
              const active = activeDim === d;
              return (
                <button
                  key={d}
                  type="button"
                  disabled={disabled}
                  onClick={() => setDimMode(d)}
                  className="h-full rounded-[8px] px-2.5 text-[12px] font-medium uppercase transition-colors disabled:opacity-40"
                  style={{
                    backgroundColor: active ? "var(--fp-surface)" : "transparent",
                    color: active ? "var(--fp-text)" : "var(--fp-text-secondary)",
                    boxShadow: active ? "var(--fp-shadow-sm)" : "none",
                  }}
                >
                  {d}
                </button>
              );
            })}
          </div>

          {/* Filters button */}
          <button
            type="button"
            onClick={() => setFiltersOpen((v) => !v)}
            className="inline-flex h-9 items-center gap-1.5 rounded-[10px] px-3 text-[13px] font-medium"
            style={{
              backgroundColor: hasActiveFilters(filters)
                ? "var(--fp-selected-bg)"
                : "var(--fp-surface)",
              color: hasActiveFilters(filters) ? "var(--fp-accent)" : "var(--fp-text)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            <Filter className="h-3.5 w-3.5" />
            Filters
          </button>

          {hasActiveFilters(filters) && (
            <button
              type="button"
              onClick={() => setFilters(EMPTY_FILTERS)}
              className="text-[12px] font-medium"
              style={{ color: "var(--fp-accent)" }}
            >
              Clear
            </button>
          )}
        </div>

        {/* Right visual controls */}
        <div className="flex flex-wrap items-center gap-1.5">
          {mode !== "quality" && (
            <button
              type="button"
              onClick={() => setShowCentroids((v) => !v)}
              title="Show projected centroids"
              className="inline-flex h-9 items-center gap-1.5 rounded-[10px] px-2.5 text-[12px] font-medium"
              style={{
                backgroundColor: showCentroids ? "var(--fp-selected-bg)" : "var(--fp-surface)",
                color: showCentroids ? "var(--fp-accent)" : "var(--fp-text-secondary)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <Diamond className="h-3.5 w-3.5" />
              Centroids
            </button>
          )}

          {showCentroids && selectedGroupKey && (
            <button
              type="button"
              onClick={() => setShowCentroidLines((v) => !v)}
              className="inline-flex h-9 items-center rounded-[10px] px-2.5 text-[12px] font-medium"
              style={{
                backgroundColor: showCentroidLines ? "var(--fp-selected-bg)" : "var(--fp-surface)",
                color: showCentroidLines ? "var(--fp-accent)" : "var(--fp-text-secondary)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              Links
            </button>
          )}

          <button
            type="button"
            onClick={() => setShowAxes((v) => !v)}
            title="Show coordinate axes"
            className="inline-flex h-9 items-center gap-1.5 rounded-[10px] px-2.5 text-[12px] font-medium"
            style={{
              backgroundColor: showAxes ? "var(--fp-selected-bg)" : "var(--fp-surface)",
              color: showAxes ? "var(--fp-accent)" : "var(--fp-text-secondary)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            <Axis3D className="h-3.5 w-3.5" />
            Axes
          </button>

          {activeDim === "3d" && (
            <button
              type="button"
              onClick={() => setAutoRotate((v) => !v)}
              title={autoRotate ? "Pause rotation" : "Slow auto-rotate"}
              aria-label={autoRotate ? "Pause rotation" : "Start rotation"}
              className="flex h-9 w-9 items-center justify-center rounded-[10px]"
              style={{
                backgroundColor: autoRotate ? "var(--fp-selected-bg)" : "var(--fp-surface)",
                color: autoRotate ? "var(--fp-accent)" : "var(--fp-text-secondary)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              {autoRotate ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            </button>
          )}

          <button
            type="button"
            onClick={triggerCameraReset}
            title="Reset view"
            aria-label="Reset view"
            className="flex h-9 w-9 items-center justify-center rounded-[10px]"
            style={{
              backgroundColor: "var(--fp-surface)",
              color: "var(--fp-text-secondary)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => void toggleFullscreen()}
            title={isFullscreen ? "Exit fullscreen" : "Fullscreen"}
            aria-label={isFullscreen ? "Exit fullscreen" : "Fullscreen"}
            className="flex h-9 w-9 items-center justify-center rounded-[10px]"
            style={{
              backgroundColor: "var(--fp-surface)",
              color: "var(--fp-text-secondary)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            {isFullscreen ? (
              <Minimize2 className="h-3.5 w-3.5" />
            ) : (
              <Maximize2 className="h-3.5 w-3.5" />
            )}
          </button>
        </div>

        {/* Filters popover */}
        {filtersOpen && (
          <div
            className="absolute left-0 top-11 z-30 w-full max-w-[360px] space-y-4 rounded-[16px] p-4"
            style={{
              backgroundColor: "var(--fp-surface)",
              border: "1px solid var(--fp-divider)",
              boxShadow: "var(--fp-shadow-md)",
            }}
          >
            <div>
              <div className="mb-1.5 text-[12px] font-medium" style={{ color: "var(--fp-text)" }}>
                Participants
              </div>
              <div className="flex flex-wrap gap-1.5">
                {payload.facets.participants.map((p) => {
                  const active = filters.participants.includes(p.code);
                  return (
                    <button
                      key={p.code}
                      type="button"
                      onClick={() => toggleFilterItem("participants", p.code)}
                      className="rounded-[8px] px-2.5 py-1 text-[12px]"
                      style={{
                        backgroundColor: active ? "var(--fp-selected-bg)" : "var(--fp-surface-muted)",
                        color: active ? "var(--fp-accent)" : "var(--fp-text)",
                      }}
                    >
                      {p.code} ({p.count})
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-[12px] font-medium" style={{ color: "var(--fp-text)" }}>
                Sessions
              </div>
              <div className="flex flex-wrap gap-1.5">
                {payload.facets.sessions.map((s) => {
                  const active = filters.sessions.includes(s.code);
                  return (
                    <button
                      key={s.code}
                      type="button"
                      onClick={() => toggleFilterItem("sessions", s.code)}
                      className="rounded-[8px] px-2.5 py-1 text-[12px]"
                      style={{
                        backgroundColor: active ? "var(--fp-selected-bg)" : "var(--fp-surface-muted)",
                        color: active ? "var(--fp-accent)" : "var(--fp-text)",
                      }}
                    >
                      {s.code} ({s.participant_code})
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-[12px] font-medium" style={{ color: "var(--fp-text)" }}>
                Head pose
              </div>
              <div className="flex flex-wrap gap-1.5">
                {payload.facets.poses.map((p) => {
                  const active = filters.poses.includes(p.pose);
                  return (
                    <button
                      key={p.pose}
                      type="button"
                      onClick={() => toggleFilterItem("poses", p.pose)}
                      className="rounded-[8px] px-2.5 py-1 text-[12px] capitalize"
                      style={{
                        backgroundColor: active ? "var(--fp-selected-bg)" : "var(--fp-surface-muted)",
                        color: active ? "var(--fp-accent)" : "var(--fp-text)",
                      }}
                    >
                      {p.pose} ({p.count})
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-[12px]">
                <span className="font-medium" style={{ color: "var(--fp-text)" }}>
                  Minimum quality
                </span>
                <span className="tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
                  {filters.minQuality.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="0.95"
                step="0.05"
                value={filters.minQuality}
                onChange={(e) => setFilters((f) => ({ ...f, minQuality: Number(e.target.value) }))}
                className="w-full accent-[#2859D9]"
              />
            </div>

            {mode === "dbscan" && (
              <label className="flex cursor-pointer items-center gap-2 text-[12px]" style={{ color: "var(--fp-text)" }}>
                <input
                  type="checkbox"
                  checked={filters.showNoise}
                  onChange={(e) => setFilters((f) => ({ ...f, showNoise: e.target.checked }))}
                  className="accent-[#2859D9]"
                />
                Show noise points
              </label>
            )}

            <div className="flex justify-between pt-2" style={{ borderTop: "1px solid var(--fp-divider)" }}>
              <button
                type="button"
                onClick={() => setFilters(EMPTY_FILTERS)}
                className="text-[12px] font-medium"
                style={{ color: "var(--fp-text-secondary)" }}
              >
                Reset filters
              </button>
              <button
                type="button"
                onClick={() => setFiltersOpen(false)}
                className="text-[12px] font-medium"
                style={{ color: "var(--fp-accent)" }}
              >
                Done
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Main visualization + contextual inspector */}
      <div className="flex min-h-[460px] flex-1 flex-col gap-3 lg:min-h-0 lg:flex-row">
        <div
          className="relative min-h-[420px] flex-1 overflow-hidden rounded-[20px] lg:min-h-0"
          style={{
            backgroundColor: isDark ? "#16181C" : "#FAFBFD",
            border: "1px solid var(--fp-divider)",
          }}
        >
          {visibleSamples.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center px-6 text-center">
              <p className="text-[15px]" style={{ color: "var(--fp-text-secondary)" }}>
                No samples match your current filters.
              </p>
              <button
                type="button"
                onClick={() => setFilters(EMPTY_FILTERS)}
                className="mt-4 h-10 rounded-[10px] px-4 text-[13px] font-medium"
                style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
              >
                Clear filters
              </button>
            </div>
          ) : activeDim === "3d" ? (
            <Suspense
              fallback={
                <div className="flex h-full items-center justify-center text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Preparing 3D view...
                </div>
              }
            >
              <UniverseCanvas3D
                items={renderItems}
                centroids={centroids}
                showCentroids={showCentroids}
                showCentroidLines={showCentroidLines}
                showAxes={showAxes}
                autoRotate={autoRotate}
                selectedGroupKey={selectedGroupKey}
                getSampleGroup={getGroup}
                neighbors={neighbors}
                showNeighborLines={showNeighborLines}
                selectedSampleId={selectedSampleId}
                hoveredSampleId={hoveredSampleId}
                isDark={isDark}
                cameraRequest={cameraRequest}
                onSelectSample={(id) => {
                  setSelectedSampleId(id);
                  if (id) setSelectedGroupKey(null);
                  setNeighbors(null);
                }}
                onHoverSample={setHoveredSampleId}
                onWebglLost={() => {
                  setWebglUnavailable(true);
                  setDimMode("2d");
                }}
              />
            </Suspense>
          ) : (
            <UniverseCanvas2D
              items={renderItems}
              centroids={centroids}
              showCentroids={showCentroids}
              showCentroidLines={showCentroidLines}
              showAxes={showAxes}
              selectedGroupKey={selectedGroupKey}
              getSampleGroup={getGroup}
              neighbors={neighbors}
              showNeighborLines={showNeighborLines}
              selectedSampleId={selectedSampleId}
              hoveredSampleId={hoveredSampleId}
              isDark={isDark}
              variancePc1={payload.pca?.variance_pc1 ?? null}
              variancePc2={payload.pca?.variance_pc2 ?? null}
              resetNonce={reset2dNonce}
              onSelectSample={(id) => {
                setSelectedSampleId(id);
                if (id) setSelectedGroupKey(null);
                setNeighbors(null);
              }}
              onHoverSample={setHoveredSampleId}
            />
          )}

          {/* Minimal hover tooltip */}
          {hoveredSample && (
            <div
              className="pointer-events-none absolute left-4 top-4 rounded-[10px] px-3 py-2 text-[12px]"
              style={{
                backgroundColor: isDark ? "rgba(26, 28, 32, 0.92)" : "rgba(255, 255, 255, 0.94)",
                border: "1px solid var(--fp-divider)",
                boxShadow: "var(--fp-shadow-sm)",
                color: "var(--fp-text)",
              }}
            >
              <div className="font-medium">
                {hoveredSample.sample_id} · {hoveredSample.participant_code}
              </div>
              <div className="capitalize" style={{ color: "var(--fp-text-secondary)" }}>
                {hoveredSample.pose_category} · Quality{" "}
                {hoveredSample.quality_score?.toFixed(2) ?? "—"}
              </div>
            </div>
          )}

          {/* Compact cluster evaluation pill (when in K-Means / DBSCAN / Hierarchical) */}
          {isClusterMode && activeClusterMetrics && (
            <div
              className="pointer-events-none absolute right-4 top-4 flex flex-wrap gap-3 rounded-[10px] px-3 py-1.5 text-[12px]"
              style={{
                backgroundColor: isDark ? "rgba(26, 28, 32, 0.9)" : "rgba(255, 255, 255, 0.92)",
                border: "1px solid var(--fp-divider)",
                color: "var(--fp-text-secondary)",
              }}
            >
              <span>
                <strong style={{ color: "var(--fp-text)" }}>
                  {activeClusterMetrics.n_clusters}
                </strong>{" "}
                clusters
              </span>
              {mode === "dbscan" && (
                <span>
                  <strong style={{ color: "var(--fp-text)" }}>
                    {activeClusterMetrics.noise_count}
                  </strong>{" "}
                  noise · min {activeClusterMetrics.min_samples}
                </span>
              )}
              {activeClusterMetrics.silhouette !== null && (
                <span>
                  Sil{" "}
                  <strong style={{ color: "var(--fp-text)" }}>
                    {activeClusterMetrics.silhouette.toFixed(3)}
                  </strong>
                </span>
              )}
              {activeClusterMetrics.ari !== null && (
                <span>
                  ARI{" "}
                  <strong style={{ color: "var(--fp-text)" }}>
                    {activeClusterMetrics.ari.toFixed(3)}
                  </strong>
                </span>
              )}
            </div>
          )}

          {/* Minimal interactive legend inside bottom edge */}
          <div
            className="absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none"
          >
            {mode === "quality" ? (
              <div
                className="pointer-events-auto flex items-center gap-2.5 rounded-[10px] px-3 py-1.5 text-[11px]"
                style={{
                  backgroundColor: isDark ? "rgba(26, 28, 32, 0.9)" : "rgba(255, 255, 255, 0.92)",
                  border: "1px solid var(--fp-divider)",
                  color: "var(--fp-text-secondary)",
                }}
              >
                <span>{(payload.facets.quality_range?.min ?? 0).toFixed(2)}</span>
                <span
                  className="h-2.5 w-28 rounded-full"
                  style={{
                    background: isDark
                      ? "linear-gradient(90deg, rgb(72,66,138), rgb(45,148,146), rgb(235,192,74))"
                      : "linear-gradient(90deg, rgb(63,56,130), rgb(18,132,119), rgb(204,134,24))",
                  }}
                />
                <span>{(payload.facets.quality_range?.max ?? 1).toFixed(2)}</span>
              </div>
            ) : (
              <div className="pointer-events-auto flex flex-wrap gap-1.5">
                {legendEntries.map((entry) => {
                  const active = selectedGroupKey === entry.key;
                  return (
                    <button
                      key={entry.key}
                      type="button"
                      onClick={() => focusGroup(entry.key)}
                      className="inline-flex items-center gap-1.5 rounded-[9px] px-2.5 py-1 text-[12px] font-medium transition-opacity"
                      style={{
                        backgroundColor: active
                          ? "var(--fp-selected-bg)"
                          : isDark
                            ? "rgba(26, 28, 32, 0.88)"
                            : "rgba(255, 255, 255, 0.9)",
                        color: "var(--fp-text)",
                        border: active
                          ? "1px solid var(--fp-accent)"
                          : "1px solid var(--fp-divider)",
                        opacity: selectedGroupKey && !active ? 0.55 : 1,
                      }}
                    >
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: entry.color }}
                      />
                      <span>{entry.label}</span>
                      <span style={{ color: "var(--fp-text-secondary)" }}>
                        {entry.count}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}

            {webglUnavailable && (
              <span
                className="pointer-events-auto rounded-[8px] px-2.5 py-1 text-[11px]"
                style={{
                  backgroundColor: isDark ? "rgba(26, 28, 32, 0.9)" : "rgba(255, 255, 255, 0.92)",
                  border: "1px solid var(--fp-divider)",
                  color: "var(--fp-text-secondary)",
                }}
              >
                2D fallback (WebGL unavailable)
              </span>
            )}
          </div>
        </div>

        {/* Contextual inspector (only rendered when something is selected) */}
        <SampleInspector
          payload={payload}
          mode={mode}
          selectedK={selectedK}
          selectedEps={selectedEps}
          selectedSample={selectedSample}
          selectedParticipantCode={mode === "identity" ? selectedGroupKey : null}
          neighbors={neighbors}
          neighborsLoading={neighborsLoading}
          showNeighborLines={showNeighborLines}
          onFocusSample={focusSample}
          onShowSameParticipant={(code) => {
            setFilters((prev) => ({ ...prev, participants: [code] }));
            setSelectedSampleId(null);
            setNeighbors(null);
          }}
          onFindNeighbors={(id) => void handleFindNeighbors(id)}
          onToggleNeighborLines={() => setShowNeighborLines((v) => !v)}
          onSelectNeighbor={(id) => {
            setSelectedSampleId(id);
            const found = payload.samples.find((s) => s.sample_id === id);
            if (found) focusSample(found);
          }}
          onClear={clearSelection}
        />
      </div>

      {showEducation && (
        <EducationPanel payload={payload} onClose={() => setShowEducation(false)} />
      )}
    </div>
  );
}
