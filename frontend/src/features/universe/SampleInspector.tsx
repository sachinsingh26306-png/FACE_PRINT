import { Crosshair, Filter, GitBranch, X } from "lucide-react";
import type {
  UniverseMode,
  UniverseNeighborsResponse,
  UniversePayload,
  UniverseSample,
} from "@/types/universe";
import { getClusterAssignment } from "@/features/universe/colorScale";

interface SampleInspectorProps {
  payload: UniversePayload;
  mode: UniverseMode;
  selectedK: number;
  selectedEps: string;
  selectedSample: UniverseSample | null;
  selectedParticipantCode: string | null;
  neighbors: UniverseNeighborsResponse | null;
  neighborsLoading: boolean;
  showNeighborLines: boolean;
  onFocusSample: (sample: UniverseSample) => void;
  onShowSameParticipant: (participantCode: string) => void;
  onFindNeighbors: (sampleId: string) => void;
  onToggleNeighborLines: () => void;
  onSelectNeighbor: (sampleId: string) => void;
  onClear: () => void;
}

function fmt(val: number | null | undefined, digits = 2, suffix = ""): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${val.toFixed(digits)}${suffix}`;
}

export function SampleInspector({
  payload,
  mode,
  selectedK,
  selectedEps,
  selectedSample,
  selectedParticipantCode,
  neighbors,
  neighborsLoading,
  showNeighborLines,
  onFocusSample,
  onShowSameParticipant,
  onFindNeighbors,
  onToggleNeighborLines,
  onSelectNeighbor,
  onClear,
}: SampleInspectorProps) {
  if (!selectedSample && !selectedParticipantCode) return null;

  // Participant-level inspector (when selected from legend)
  if (!selectedSample && selectedParticipantCode) {
    const pSamples = payload.samples.filter(
      (s) => s.participant_code === selectedParticipantCode,
    );
    const sessions = new Set(pSamples.map((s) => s.session_code)).size;
    const validQ = pSamples.map((s) => s.quality_score).filter((v): v is number => v != null);
    const avgQ = validQ.length > 0 ? validQ.reduce((a, b) => a + b, 0) / validQ.length : null;
    const avgCos =
      pSamples.length > 0
        ? pSamples.reduce((a, b) => a + b.cosine_to_centroid_128d, 0) / pSamples.length
        : null;

    const poseCounts = pSamples.reduce<Record<string, number>>((acc, s) => {
      acc[s.pose_category] = (acc[s.pose_category] ?? 0) + 1;
      return acc;
    }, {});

    return (
      <aside
        className="flex w-full flex-col gap-4 rounded-[18px] p-5 lg:w-[290px] lg:shrink-0"
        style={{
          backgroundColor: "var(--fp-surface)",
          border: "1px solid var(--fp-divider)",
          boxShadow: "var(--fp-shadow-sm)",
        }}
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Participant
            </div>
            <div className="text-[18px] font-semibold" style={{ color: "var(--fp-text)" }}>
              {selectedParticipantCode}
            </div>
          </div>
          <button
            type="button"
            onClick={onClear}
            aria-label="Clear selection"
            className="flex h-7 w-7 items-center justify-center rounded-full"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <dl className="grid grid-cols-2 gap-3 text-[13px]">
          <div>
            <dt className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Samples
            </dt>
            <dd className="font-medium" style={{ color: "var(--fp-text)" }}>
              {pSamples.length}
            </dd>
          </div>
          <div>
            <dt className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Sessions
            </dt>
            <dd className="font-medium" style={{ color: "var(--fp-text)" }}>
              {sessions}
            </dd>
          </div>
          <div>
            <dt className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Avg quality
            </dt>
            <dd className="font-medium" style={{ color: "var(--fp-text)" }}>
              {fmt(avgQ, 2)}
            </dd>
          </div>
          <div>
            <dt className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              128-D cohesion
            </dt>
            <dd className="font-medium" style={{ color: "var(--fp-text)" }}>
              {fmt(avgCos, 3)}
            </dd>
          </div>
        </dl>

        <div className="pt-3" style={{ borderTop: "1px solid var(--fp-divider)" }}>
          <div className="mb-2 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Pose breakdown
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(poseCounts).map(([pose, count]) => (
              <span
                key={pose}
                className="rounded-[8px] px-2 py-1 text-[12px] capitalize"
                style={{
                  backgroundColor: "var(--fp-surface-muted)",
                  color: "var(--fp-text)",
                }}
              >
                {pose}: {count}
              </span>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={onClear}
          className="h-9 rounded-[10px] text-[13px] font-medium"
          style={{
            backgroundColor: "var(--fp-surface-muted)",
            color: "var(--fp-text)",
          }}
        >
          Show complete dataset
        </button>
      </aside>
    );
  }

  if (!selectedSample) return null;

  const isClusterMode =
    mode === "kmeans" || mode === "dbscan" || mode === "agglomerative";
  const clusterId = isClusterMode
    ? getClusterAssignment(payload, mode, selectedSample.sample_id, selectedK, selectedEps)
    : getClusterAssignment(
        payload,
        "kmeans",
        selectedSample.sample_id,
        payload.clusters.kmeans.default_k ?? 2,
        selectedEps,
      );

  const clusterLabel =
    clusterId === null
      ? "—"
      : clusterId === -1
        ? "Noise"
        : `Cluster ${clusterId + 1}`;

  return (
    <aside
      className="flex max-h-full w-full flex-col gap-4 overflow-y-auto rounded-[18px] p-5 lg:w-[310px] lg:shrink-0"
      style={{
        backgroundColor: "var(--fp-surface)",
        border: "1px solid var(--fp-divider)",
        boxShadow: "var(--fp-shadow-sm)",
      }}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Selected sample
          </div>
          <div className="text-[17px] font-semibold" style={{ color: "var(--fp-text)" }}>
            {selectedSample.sample_id} · {selectedSample.participant_code}
          </div>
        </div>
        <button
          type="button"
          onClick={onClear}
          aria-label="Clear selection"
          className="flex h-7 w-7 items-center justify-center rounded-full"
          style={{ color: "var(--fp-text-secondary)" }}
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Primary attributes */}
      <dl className="grid grid-cols-2 gap-x-3 gap-y-2.5 text-[13px]">
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Session</dt>
          <dd className="font-medium" style={{ color: "var(--fp-text)" }}>
            {selectedSample.session_code}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Head pose</dt>
          <dd className="font-medium capitalize" style={{ color: "var(--fp-text)" }}>
            {selectedSample.pose_category}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Quality</dt>
          <dd className="font-medium tabular-nums" style={{ color: "var(--fp-text)" }}>
            {fmt(selectedSample.quality_score, 3)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>
            {isClusterMode ? "Cluster" : "K-Means group"}
          </dt>
          <dd className="font-medium" style={{ color: "var(--fp-text)" }}>
            {clusterLabel}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Brightness</dt>
          <dd className="tabular-nums" style={{ color: "var(--fp-text)" }}>
            {fmt(selectedSample.brightness, 1)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Sharpness</dt>
          <dd className="tabular-nums" style={{ color: "var(--fp-text)" }}>
            {fmt(selectedSample.sharpness, 1)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Contrast</dt>
          <dd className="tabular-nums" style={{ color: "var(--fp-text)" }}>
            {fmt(selectedSample.contrast, 1)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>Centroid dist (128-D)</dt>
          <dd className="tabular-nums" style={{ color: "var(--fp-text)" }}>
            {fmt(selectedSample.l2_to_centroid_128d, 3)}
          </dd>
        </div>
      </dl>

      {/* Head orientation & PCA coords */}
      <div className="space-y-2 pt-3 text-[12px]" style={{ borderTop: "1px solid var(--fp-divider)" }}>
        <div className="flex justify-between">
          <span style={{ color: "var(--fp-text-secondary)" }}>Orientation (Y / P / R)</span>
          <span className="tabular-nums" style={{ color: "var(--fp-text)" }}>
            {fmt(selectedSample.yaw, 1, "°")} / {fmt(selectedSample.pitch, 1, "°")} /{" "}
            {fmt(selectedSample.roll, 1, "°")}
          </span>
        </div>
        <div className="flex justify-between">
          <span style={{ color: "var(--fp-text-secondary)" }}>PCA (x, y, z)</span>
          <span className="tabular-nums" style={{ color: "var(--fp-text)" }}>
            {selectedSample.x.toFixed(2)}, {selectedSample.y.toFixed(2)}
            {selectedSample.z !== null ? `, ${selectedSample.z.toFixed(2)}` : ""}
          </span>
        </div>
      </div>

      {/* Contextual actions */}
      <div className="grid grid-cols-2 gap-2 pt-2" style={{ borderTop: "1px solid var(--fp-divider)" }}>
        <button
          type="button"
          onClick={() => onFocusSample(selectedSample)}
          className="inline-flex h-9 items-center justify-center gap-1.5 rounded-[10px] px-2 text-[12px] font-medium"
          style={{
            backgroundColor: "var(--fp-surface-muted)",
            color: "var(--fp-text)",
          }}
        >
          <Crosshair className="h-3.5 w-3.5" />
          Focus
        </button>
        <button
          type="button"
          onClick={() => onShowSameParticipant(selectedSample.participant_code)}
          className="inline-flex h-9 items-center justify-center gap-1.5 rounded-[10px] px-2 text-[12px] font-medium"
          style={{
            backgroundColor: "var(--fp-surface-muted)",
            color: "var(--fp-text)",
          }}
        >
          <Filter className="h-3.5 w-3.5" />
          Same person
        </button>
      </div>

      <button
        type="button"
        onClick={() => onFindNeighbors(selectedSample.sample_id)}
        disabled={neighborsLoading}
        className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-[10px] text-[13px] font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
        style={{
          backgroundColor: "var(--fp-selected-bg)",
          color: "var(--fp-accent)",
        }}
      >
        <GitBranch className="h-3.5 w-3.5" />
        {neighborsLoading ? "Finding nearest..." : "Find nearest samples"}
      </button>

      {/* Nearest neighbors list (128-D cosine vs projected distance) */}
      {neighbors && neighbors.sample_id === selectedSample.sample_id && (
        <div className="space-y-2 pt-3" style={{ borderTop: "1px solid var(--fp-divider)" }}>
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium" style={{ color: "var(--fp-text)" }}>
              Nearest neighbours (128-D)
            </span>
            <label className="flex cursor-pointer items-center gap-1.5 text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>
              <input
                type="checkbox"
                checked={showNeighborLines}
                onChange={onToggleNeighborLines}
                className="accent-[#2859D9]"
              />
              Lines
            </label>
          </div>

          <div className="space-y-1.5">
            {neighbors.neighbors.map((nb) => (
              <button
                key={nb.sample_id}
                type="button"
                onClick={() => onSelectNeighbor(nb.sample_id)}
                className="flex w-full items-center justify-between rounded-[9px] px-2.5 py-2 text-left text-[12px] transition-colors"
                style={{
                  backgroundColor: "var(--fp-bg)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                <div>
                  <div className="font-medium" style={{ color: "var(--fp-text)" }}>
                    {nb.sample_id} · {nb.participant_code}
                  </div>
                  <div className="text-[11px] capitalize" style={{ color: "var(--fp-text-secondary)" }}>
                    {nb.pose_category} · 3D dist {nb.projected_distance.toFixed(2)}
                  </div>
                </div>
                <div className="text-right">
                  <div className="font-medium tabular-nums" style={{ color: "var(--fp-accent)" }}>
                    {nb.cosine_similarity_128d.toFixed(3)}
                  </div>
                  <div className="text-[10px]" style={{ color: "var(--fp-text-secondary)" }}>
                    128-D cos
                  </div>
                </div>
              </button>
            ))}
          </div>

          <p className="text-[11px] leading-relaxed" style={{ color: "var(--fp-text-secondary)" }}>
            {neighbors.note}
          </p>
        </div>
      )}
    </aside>
  );
}
