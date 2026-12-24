import { useMemo, useRef, useState, type MouseEvent, type WheelEvent } from "react";
import type {
  ProjectedCentroid,
  UniverseNeighborsResponse,
  UniverseSample,
} from "@/types/universe";
import type { RenderableSample } from "@/features/universe/UniverseCanvas3D";

interface UniverseCanvas2DProps {
  items: RenderableSample[];
  centroids: Array<ProjectedCentroid & { scenePos: [number, number, number] }>;
  showCentroids: boolean;
  showCentroidLines: boolean;
  showAxes: boolean;
  selectedGroupKey: string | null;
  getSampleGroup: (sample: UniverseSample) => string;
  neighbors: UniverseNeighborsResponse | null;
  showNeighborLines: boolean;
  selectedSampleId: string | null;
  hoveredSampleId: string | null;
  isDark: boolean;
  variancePc1: number | null;
  variancePc2: number | null;
  resetNonce: number;
  onSelectSample: (sampleId: string | null) => void;
  onHoverSample: (sampleId: string | null) => void;
}

export function UniverseCanvas2D({
  items,
  centroids,
  showCentroids,
  showCentroidLines,
  showAxes,
  selectedGroupKey,
  getSampleGroup,
  neighbors,
  showNeighborLines,
  selectedSampleId,
  hoveredSampleId,
  isDark,
  variancePc1,
  variancePc2,
  resetNonce,
  onSelectSample,
  onHoverSample,
}: UniverseCanvas2DProps) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const lastResetRef = useRef(resetNonce);
  const dragRef = useRef<{ active: boolean; x: number; y: number; px: number; py: number }>({
    active: false,
    x: 0,
    y: 0,
    px: 0,
    py: 0,
  });

  if (lastResetRef.current !== resetNonce) {
    lastResetRef.current = resetNonce;
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  const width = 900;
  const height = 560;
  const cx = width / 2 + pan.x;
  const cy = height / 2 + pan.y;
  const scale = 82 * zoom;

  const toScreen = (pos: [number, number, number]) => ({
    sx: cx + pos[0] * scale,
    sy: cy - pos[1] * scale,
  });

  const itemById = useMemo(() => {
    const map = new Map<string, RenderableSample>();
    for (const item of items) map.set(item.sample.sample_id, item);
    return map;
  }, [items]);

  const handleWheel = (e: WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 0.9 : 1.11;
    setZoom((z) => Math.max(0.45, Math.min(6, z * factor)));
  };

  const handleMouseDown = (e: MouseEvent<SVGSVGElement>) => {
    dragRef.current = { active: true, x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };

  const handleMouseMove = (e: MouseEvent<SVGSVGElement>) => {
    if (!dragRef.current.active) return;
    setPan({
      x: dragRef.current.px + (e.clientX - dragRef.current.x),
      y: dragRef.current.py + (e.clientY - dragRef.current.y),
    });
  };

  const stopDrag = () => {
    dragRef.current.active = false;
  };

  const bg = isDark ? "#16181C" : "#FAFBFD";
  const axisStroke = isDark ? "#333842" : "#DCE1EA";
  const labelColor = isDark ? "#8B93A1" : "#626873";
  const dimFill = isDark ? "#2A2E36" : "#DCE1E9";

  const originItem = selectedSampleId ? itemById.get(selectedSampleId) ?? null : null;
  const focusedCentroid = selectedGroupKey
    ? centroids.find((c) => c.key === selectedGroupKey) ?? null
    : null;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="h-full w-full select-none"
      style={{ backgroundColor: bg, cursor: dragRef.current.active ? "grabbing" : "grab" }}
      onWheel={handleWheel}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={stopDrag}
      onMouseLeave={stopDrag}
      onClick={() => onSelectSample(null)}
    >
      {/* Optional subtle coordinate axes */}
      {showAxes && (
        <g>
          <line x1={32} y1={cy} x2={width - 32} y2={cy} stroke={axisStroke} strokeWidth={1} />
          <line x1={cx} y1={28} x2={cx} y2={height - 28} stroke={axisStroke} strokeWidth={1} />
          <text x={width - 42} y={cy - 8} textAnchor="end" fill={labelColor} fontSize="11">
            PC1{variancePc1 != null ? ` (${(variancePc1 * 100).toFixed(1)}%)` : ""}
          </text>
          <text x={cx + 8} y={40} textAnchor="start" fill={labelColor} fontSize="11">
            PC2{variancePc2 != null ? ` (${(variancePc2 * 100).toFixed(1)}%)` : ""}
          </text>
        </g>
      )}

      {/* Subtle centroid-to-member lines (only when selected group focused) */}
      {showCentroids &&
        showCentroidLines &&
        focusedCentroid &&
        items
          .filter((item) => getSampleGroup(item.sample) === focusedCentroid.key)
          .map((item) => {
            const a = toScreen(focusedCentroid.scenePos);
            const b = toScreen(item.position);
            return (
              <line
                key={`cl-${item.sample.sample_id}`}
                x1={a.sx}
                y1={a.sy}
                x2={b.sx}
                y2={b.sy}
                stroke={isDark ? "#9CA3AF" : "#626873"}
                strokeOpacity={0.25}
                strokeWidth={1}
              />
            );
          })}

      {/* Nearest-neighbour lines */}
      {showNeighborLines &&
        originItem &&
        neighbors?.neighbors.map((nb) => {
          const dest = itemById.get(nb.sample_id);
          if (!dest) return null;
          const a = toScreen(originItem.position);
          const b = toScreen(dest.position);
          return (
            <line
              key={`nb-${nb.sample_id}`}
              x1={a.sx}
              y1={a.sy}
              x2={b.sx}
              y2={b.sy}
              stroke={isDark ? "#8FAEFF" : "#2859D9"}
              strokeOpacity={0.55}
              strokeWidth={1.25}
            />
          );
        })}

      {/* Samples (dimmed drawn first, active on top) */}
      {[...items]
        .sort((a, b) => Number(b.dimmed) - Number(a.dimmed))
        .map((item) => {
          const { sx, sy } = toScreen(item.position);
          const isSel = item.sample.sample_id === selectedSampleId;
          const isHov = item.sample.sample_id === hoveredSampleId;
          const r = isSel ? 7.5 : isHov || item.isNeighbor ? 6.5 : item.dimmed ? 3.5 : 5;
          const fill = item.dimmed && !isSel && !item.isNeighbor ? dimFill : item.color;

          return (
            <g
              key={item.sample.sample_id}
              style={{ cursor: "pointer" }}
              onMouseEnter={() => onHoverSample(item.sample.sample_id)}
              onMouseLeave={() => onHoverSample(null)}
              onClick={(e) => {
                e.stopPropagation();
                onSelectSample(item.sample.sample_id);
              }}
            >
              {(isSel || isHov) && (
                <circle
                  cx={sx}
                  cy={sy}
                  r={r + 4}
                  fill="none"
                  stroke={isSel ? (isDark ? "#F5F6F8" : "#191B1F") : item.color}
                  strokeWidth={isSel ? 1.8 : 1.25}
                  strokeOpacity={0.75}
                />
              )}
              <circle cx={sx} cy={sy} r={r} fill={fill} opacity={item.dimmed ? 0.45 : 0.92} />
            </g>
          );
        })}

      {/* Projected centroid diamonds */}
      {showCentroids &&
        centroids.map((c) => {
          const { sx, sy } = toScreen(c.scenePos);
          const d = selectedGroupKey === c.key ? 9 : 7;
          return (
            <polygon
              key={`cent-${c.key}`}
              points={`${sx},${sy - d} ${sx + d},${sy} ${sx},${sy + d} ${sx - d},${sy}`}
              fill={c.color}
              stroke={isDark ? "#F5F6F8" : "#191B1F"}
              strokeWidth={selectedGroupKey === c.key ? 1.8 : 1.2}
            />
          );
        })}
    </svg>
  );
}
