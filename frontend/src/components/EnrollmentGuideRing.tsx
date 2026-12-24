import { Check, ChevronDown, ChevronLeft, ChevronRight, ChevronUp } from "lucide-react";
import type { EnrollmentStateName, PoseCategory } from "@/types/api";

interface EnrollmentGuideRingProps {
  state: EnrollmentStateName;
  activePose: PoseCategory | null;
  progressRatio: number;
}

export function EnrollmentGuideRing({
  state,
  activePose,
  progressRatio,
}: EnrollmentGuideRingProps) {
  const isCompleted = state === "COMPLETED";
  const isValidating = state === "VALIDATING" || state === "SAVING";
  const clamped = Math.max(0, Math.min(1, progressRatio));

  // Smooth thin circular/oval progress arc
  const rx = 114;
  const ry = 136;
  const perimeter =
    Math.PI * (3 * (rx + ry) - Math.sqrt((3 * rx + ry) * (rx + 3 * ry)));
  const dashOffset = perimeter * (1 - (isCompleted || isValidating ? 1 : clamped));

  const ringColor = isCompleted ? "var(--fp-success)" : "var(--fp-accent)";

  return (
    <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
      <div className="relative h-[86%] max-h-[380px] w-auto aspect-[300/340]">
        <svg viewBox="0 0 300 340" className="h-full w-full overflow-visible">
          {/* Calm translucent guide track */}
          <ellipse
            cx="150"
            cy="170"
            rx={rx}
            ry={ry}
            fill="none"
            stroke="rgba(255, 255, 255, 0.35)"
            strokeWidth="2.5"
          />

          {/* Thin smooth progress arc reflecting REAL accepted samples */}
          <ellipse
            cx="150"
            cy="170"
            rx={rx}
            ry={ry}
            fill="none"
            stroke={ringColor}
            strokeWidth="3.5"
            strokeLinecap="round"
            strokeDasharray={perimeter}
            strokeDashoffset={dashOffset}
            transform="rotate(-90 150 170)"
            style={{
              transition: "stroke-dashoffset 260ms ease, stroke 260ms ease",
            }}
          />
        </svg>

        {/* Gentle directional movement cue */}
        {!isCompleted && !isValidating && activePose === "left" && (
          <div
            className="absolute -left-5 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full shadow-md"
            style={{ backgroundColor: "var(--fp-surface)", color: "var(--fp-accent)" }}
          >
            <ChevronLeft className="h-5 w-5" strokeWidth={2} />
          </div>
        )}
        {!isCompleted && !isValidating && activePose === "right" && (
          <div
            className="absolute -right-5 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full shadow-md"
            style={{ backgroundColor: "var(--fp-surface)", color: "var(--fp-accent)" }}
          >
            <ChevronRight className="h-5 w-5" strokeWidth={2} />
          </div>
        )}
        {!isCompleted && !isValidating && activePose === "up" && (
          <div
            className="absolute -top-5 left-1/2 flex h-10 w-10 -translate-x-1/2 items-center justify-center rounded-full shadow-md"
            style={{ backgroundColor: "var(--fp-surface)", color: "var(--fp-accent)" }}
          >
            <ChevronUp className="h-5 w-5" strokeWidth={2} />
          </div>
        )}
        {!isCompleted && !isValidating && activePose === "down" && (
          <div
            className="absolute -bottom-5 left-1/2 flex h-10 w-10 -translate-x-1/2 items-center justify-center rounded-full shadow-md"
            style={{ backgroundColor: "var(--fp-surface)", color: "var(--fp-accent)" }}
          >
            <ChevronDown className="h-5 w-5" strokeWidth={2} />
          </div>
        )}

        {/* Simple completion checkmark */}
        {isCompleted && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div
              className="flex h-16 w-16 items-center justify-center rounded-full shadow-md"
              style={{
                backgroundColor: "var(--fp-success)",
                color: "#FFFFFF",
              }}
            >
              <Check className="h-8 w-8" strokeWidth={2.4} />
            </div>
          </div>
        )}

        <div className="sr-only">Enrollment progress {Math.round(clamped * 100)}%</div>
      </div>
    </div>
  );
}
