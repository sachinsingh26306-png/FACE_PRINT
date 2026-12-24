import type { FaceDetectionItem, LandmarkPayload } from "@/types/api";

interface FaceOverlayCanvasProps {
  faces?: FaceDetectionItem[];
  landmarks?: LandmarkPayload | null;
  mirrored?: boolean;
  showLandmarks?: boolean;
  showBbox?: boolean;
  tone?: "accent" | "success" | "error" | "neutral";
}

const TONE_VARS = {
  accent: "var(--fp-accent)",
  success: "var(--fp-success)",
  error: "var(--fp-error)",
  neutral: "rgba(255, 255, 255, 0.72)",
} as const;

export function FaceOverlayCanvas({
  faces = [],
  landmarks = null,
  mirrored = true,
  showLandmarks = true,
  showBbox = false,
  tone = "accent",
}: FaceOverlayCanvasProps) {
  const stroke = TONE_VARS[tone];
  const mapX = (x: number) => (mirrored ? (1 - x) * 100 : x * 100);
  const mapY = (y: number) => y * 100;

  return (
    <svg
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
    >
      {/* Subtle rounded face framing rectangle */}
      {showBbox &&
        faces.map((face, idx) => {
          const x = mirrored ? (1 - face.bbox.x - face.bbox.w) * 100 : face.bbox.x * 100;
          const y = face.bbox.y * 100;
          const w = face.bbox.w * 100;
          const h = face.bbox.h * 100;
          return (
            <rect
              key={idx}
              x={x}
              y={y}
              width={w}
              height={h}
              rx={Math.min(w, h) * 0.14}
              fill="none"
              stroke={stroke}
              strokeOpacity="0.85"
              strokeWidth="0.45"
            />
          );
        })}

      {/* Soft optional facial landmark contours */}
      {showLandmarks && landmarks && (
        <g>
          {Object.entries(landmarks.contours).map(([name, pts]) => {
            if (name === "keypoints") {
              return pts.map(([px, py], i) => (
                <circle
                  key={`${name}-${i}`}
                  cx={mapX(px)}
                  cy={mapY(py)}
                  r="0.65"
                  fill={stroke}
                  fillOpacity="0.8"
                />
              ));
            }
            if (pts.length < 2) return null;
            const d = pts
              .map(
                ([px, py], i) =>
                  `${i === 0 ? "M" : "L"} ${mapX(px).toFixed(2)} ${mapY(py).toFixed(2)}`,
              )
              .join(" ");
            return (
              <path
                key={name}
                d={d}
                fill="none"
                stroke={name === "oval" ? "#FFFFFF" : stroke}
                strokeOpacity={name === "oval" ? 0.35 : 0.65}
                strokeWidth="0.28"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            );
          })}
        </g>
      )}
    </svg>
  );
}
