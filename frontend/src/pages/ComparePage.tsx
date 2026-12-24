import { useCallback, useEffect, useState, type ChangeEvent } from "react";
import { Camera, RotateCcw, Upload, User } from "lucide-react";
import { FaceOverlayCanvas } from "@/components/FaceOverlayCanvas";
import { GroupPhotoCompare } from "@/features/compare/GroupPhotoCompare";
import { useWebcam } from "@/hooks/useWebcam";
import { compareFaces, listParticipants } from "@/services/api";
import type { CompareInputMeta, ComparisonResult, ParticipantSummary } from "@/types/api";

type InputMode = "upload" | "webcam" | "profile";

interface CompareSlotState {
  mode: InputMode;
  file: Blob | null;
  previewUrl: string | null;
  participantId: string;
}

const EMPTY_SLOT: CompareSlotState = {
  mode: "upload",
  file: null,
  previewUrl: null,
  participantId: "",
};

function CompareSlotPanel({
  title,
  slot,
  participants,
  resultMeta,
  onChange,
  onRequestWebcam,
}: {
  title: string;
  slot: CompareSlotState;
  participants: ParticipantSummary[];
  resultMeta: CompareInputMeta | null;
  onChange: (next: CompareSlotState) => void;
  onRequestWebcam: () => void;
}) {
  const handleFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (slot.previewUrl) URL.revokeObjectURL(slot.previewUrl);
    onChange({
      mode: "upload",
      file,
      previewUrl: URL.createObjectURL(file),
      participantId: "",
    });
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2 px-1">
        <span className="text-[14px] font-medium" style={{ color: "var(--fp-text)" }}>
          {title}
        </span>
        <div
          className="inline-flex rounded-[10px] p-0.5"
          style={{ backgroundColor: "var(--fp-surface-muted)" }}
        >
          {(
            [
              { id: "upload", label: "Photo" },
              { id: "webcam", label: "Camera" },
              { id: "profile", label: "Profile" },
            ] as { id: InputMode; label: string }[]
          ).map(({ id, label }) => {
            const active = slot.mode === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  if (id === "webcam") {
                    onRequestWebcam();
                  } else {
                    onChange({ ...slot, mode: id });
                  }
                }}
                className="rounded-[8px] px-2.5 py-1 text-[12px] font-medium transition-colors"
                style={{
                  backgroundColor: active ? "var(--fp-surface)" : "transparent",
                  color: active ? "var(--fp-text)" : "var(--fp-text-secondary)",
                  boxShadow: active ? "var(--fp-shadow-sm)" : "none",
                }}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      <div
        className="relative flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-[20px]"
        style={{
          backgroundColor: "var(--fp-surface)",
          border: "1px solid var(--fp-divider)",
          boxShadow: "var(--fp-shadow-sm)",
        }}
      >
        {slot.mode === "profile" ? (
          <div className="w-full max-w-[260px] px-4 text-center">
            <div
              className="mx-auto flex h-12 w-12 items-center justify-center rounded-full"
              style={{
                backgroundColor: "var(--fp-selected-bg)",
                color: "var(--fp-accent)",
              }}
            >
              <User className="h-5 w-5" strokeWidth={1.75} />
            </div>
            <select
              value={slot.participantId}
              onChange={(e) =>
                onChange({
                  ...slot,
                  participantId: e.target.value,
                  file: null,
                  previewUrl: null,
                })
              }
              className="mt-4 h-11 w-full rounded-[12px] px-3 text-[14px] outline-none"
              style={{
                backgroundColor: "var(--fp-bg)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <option value="">Choose a saved profile</option>
              {participants.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.display_name}
                </option>
              ))}
            </select>
            {participants.length === 0 && (
              <p className="mt-2.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
                No saved profiles yet.
              </p>
            )}
          </div>
        ) : slot.previewUrl ? (
          <>
            <img
              src={slot.previewUrl}
              alt={title}
              className="h-full w-full object-contain"
            />
            {resultMeta && resultMeta.face && (
              <FaceOverlayCanvas
                faces={[resultMeta.face]}
                landmarks={null}
                mirrored={false}
                showLandmarks={false}
                showBbox
                tone="accent"
              />
            )}
            <label
              className="absolute bottom-3 right-3 cursor-pointer rounded-[10px] px-3 py-1.5 text-[12px] font-medium backdrop-blur-md"
              style={{
                backgroundColor: "rgba(17, 18, 20, 0.72)",
                color: "#FFFFFF",
              }}
            >
              Replace
              <input type="file" accept="image/*" onChange={handleFile} className="hidden" />
            </label>
          </>
        ) : (
          <label className="flex cursor-pointer flex-col items-center justify-center px-6 text-center">
            <div
              className="flex h-12 w-12 items-center justify-center rounded-full"
              style={{
                backgroundColor: "var(--fp-surface-muted)",
                color: "var(--fp-text-secondary)",
              }}
            >
              <Upload className="h-5 w-5" strokeWidth={1.7} />
            </div>
            <span
              className="mt-3 text-[14px] font-medium"
              style={{ color: "var(--fp-text)" }}
            >
              Choose a photo
            </span>
            <span
              className="mt-1 text-[13px]"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Analyzed in memory and never saved
            </span>
            <input
              type="file"
              accept="image/*"
              onChange={handleFile}
              className="hidden"
            />
          </label>
        )}
      </div>
    </div>
  );
}

export function ComparePage() {
  const webcam = useWebcam({ width: 640, height: 480 });
  const [compareMode, setCompareMode] = useState<"pair" | "group">("pair");
  const [participants, setParticipants] = useState<ParticipantSummary[]>([]);
  const [slotA, setSlotA] = useState<CompareSlotState>(EMPTY_SLOT);
  const [slotB, setSlotB] = useState<CompareSlotState>(EMPTY_SLOT);
  const [webcamTarget, setWebcamTarget] = useState<"A" | "B" | null>(null);
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void listParticipants()
      .then(setParticipants)
      .catch(() => {});
  }, []);

  const openWebcamFor = async (target: "A" | "B") => {
    setWebcamTarget(target);
    await webcam.start();
  };

  const captureForTarget = async () => {
    if (!webcamTarget) return;
    const blob = await webcam.captureJpegBlob(0.88);
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    if (webcamTarget === "A") {
      if (slotA.previewUrl) URL.revokeObjectURL(slotA.previewUrl);
      setSlotA({ mode: "webcam", file: blob, previewUrl: url, participantId: "" });
    } else {
      if (slotB.previewUrl) URL.revokeObjectURL(slotB.previewUrl);
      setSlotB({ mode: "webcam", file: blob, previewUrl: url, participantId: "" });
    }
    webcam.stop();
    setWebcamTarget(null);
    setResult(null);
  };

  const closeWebcam = () => {
    webcam.stop();
    setWebcamTarget(null);
  };

  const readyA =
    (slotA.mode === "profile" && Boolean(slotA.participantId)) ||
    (slotA.mode !== "profile" && Boolean(slotA.file));
  const readyB =
    (slotB.mode === "profile" && Boolean(slotB.participantId)) ||
    (slotB.mode !== "profile" && Boolean(slotB.file));

  const runComparison = useCallback(async () => {
    if (!readyA || !readyB) return;
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      if (slotA.mode === "profile") {
        form.append("participant_a_id", slotA.participantId);
      } else if (slotA.file) {
        form.append("image_a", slotA.file, "input_a.jpg");
      }
      if (slotB.mode === "profile") {
        form.append("participant_b_id", slotB.participantId);
      } else if (slotB.file) {
        form.append("image_b", slotB.file, "input_b.jpg");
      }
      const res = await compareFaces(form);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not compare those inputs.");
      setResult(null);
    } finally {
      setBusy(false);
    }
  }, [readyA, readyB, slotA, slotB]);

  const handleReset = () => {
    closeWebcam();
    if (slotA.previewUrl) URL.revokeObjectURL(slotA.previewUrl);
    if (slotB.previewUrl) URL.revokeObjectURL(slotB.previewUrl);
    setSlotA(EMPTY_SLOT);
    setSlotB(EMPTY_SLOT);
    setResult(null);
    setError(null);
  };

  return (
    <div className="mx-auto flex w-full max-w-[1160px] flex-1 flex-col justify-center px-5 py-10 sm:px-8">
      <div className="text-center">
        <h1
          className="text-[30px] font-semibold tracking-[-0.025em] sm:text-[34px]"
          style={{ color: "var(--fp-text)" }}
        >
          {compareMode === "pair" ? "Compare two faces" : "Find a face in a group photo"}
        </h1>
        <p
          className="mt-2 text-[15px]"
          style={{ color: "var(--fp-text-secondary)" }}
        >
          {compareMode === "pair"
            ? "Select two photos, take snapshots, or pick saved profiles."
            : "Supply one reference face and upload a group photograph analyzed locally in memory."}
        </p>

        {/* Mode Switcher: Face to face | Group photo */}
        <div
          className="mx-auto mt-5 inline-flex rounded-[12px] p-1"
          style={{
            backgroundColor: "var(--fp-surface-muted)",
            border: "1px solid var(--fp-divider)",
          }}
          role="tablist"
          aria-label="Comparison mode"
        >
          {(
            [
              { id: "pair", label: "Face to face" },
              { id: "group", label: "Group photo" },
            ] as const
          ).map(({ id, label }) => {
            const active = compareMode === id;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => {
                  closeWebcam();
                  setCompareMode(id);
                }}
                className="rounded-[9px] px-4 py-1.5 text-[13px] font-medium transition-colors"
                style={{
                  backgroundColor: active ? "var(--fp-surface)" : "transparent",
                  color: active ? "var(--fp-text)" : "var(--fp-text-secondary)",
                  boxShadow: active ? "var(--fp-shadow-sm)" : "none",
                }}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {compareMode === "group" ? (
        <GroupPhotoCompare participants={participants} />
      ) : (
        <>

      {/* Inline webcam snapshot modal */}
      {webcamTarget && (
        <div
          className="mx-auto mt-6 w-full max-w-[540px] rounded-[20px] p-4"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
            boxShadow: "var(--fp-shadow-md)",
          }}
        >
          <div className="mb-3 flex items-center justify-between">
            <span className="text-[14px] font-medium" style={{ color: "var(--fp-text)" }}>
              Take photo for Face {webcamTarget}
            </span>
            <button
              type="button"
              onClick={closeWebcam}
              className="text-[13px]"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Cancel
            </button>
          </div>
          <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[14px] bg-[#111214]">
            <video
              ref={webcam.videoRef}
              playsInline
              muted
              className="h-full w-full -scale-x-100 object-cover"
            />
          </div>
          {webcam.errorMessage && (
            <p className="mt-2 text-[13px]" style={{ color: "var(--fp-error)" }}>
              {webcam.errorMessage}
            </p>
          )}
          <div className="mt-3 flex justify-center">
            <button
              type="button"
              onClick={() => void captureForTarget()}
              disabled={webcam.status !== "active"}
              className="inline-flex h-11 items-center gap-2 rounded-[12px] px-5 text-[14px] font-medium disabled:opacity-45"
              style={{
                backgroundColor: "var(--fp-accent)",
                color: "var(--fp-accent-text)",
              }}
            >
              <Camera className="h-4 w-4" />
              Take photo
            </button>
          </div>
        </div>
      )}

      {/* Side-by-side equal comparison slots */}
      <div className="mt-8 grid gap-6 md:grid-cols-2">
        <CompareSlotPanel
          title="First face"
          slot={slotA}
          participants={participants}
          resultMeta={result?.input_a ?? null}
          onChange={(next) => {
            setSlotA(next);
            setResult(null);
          }}
          onRequestWebcam={() => void openWebcamFor("A")}
        />
        <CompareSlotPanel
          title="Second face"
          slot={slotB}
          participants={participants}
          resultMeta={result?.input_b ?? null}
          onChange={(next) => {
            setSlotB(next);
            setResult(null);
          }}
          onRequestWebcam={() => void openWebcamFor("B")}
        />
      </div>

      {/* Primary centered Compare action */}
      <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
        <button
          type="button"
          onClick={() => void runComparison()}
          disabled={!readyA || !readyB || busy}
          className="h-12 rounded-[14px] px-8 text-[15px] font-medium transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45"
          style={{
            backgroundColor: "var(--fp-accent)",
            color: "var(--fp-accent-text)",
            boxShadow: "var(--fp-shadow-sm)",
          }}
        >
          {busy ? "Comparing..." : "Compare faces"}
        </button>

        {(readyA || readyB || result) && (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex h-12 items-center gap-2 rounded-[14px] px-5 text-[14px] font-medium"
            style={{
              backgroundColor: "var(--fp-surface)",
              color: "var(--fp-text-secondary)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            <RotateCcw className="h-4 w-4" />
            Start over
          </button>
        )}
      </div>

      {error && (
        <p className="mt-4 text-center text-[14px]" style={{ color: "var(--fp-error)" }}>
          {error}
        </p>
      )}

      {/* Clean, restrained result summary */}
      {result && (
        <section
          className="mx-auto mt-8 w-full max-w-[680px] rounded-[20px] p-6 text-center"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
            boxShadow: "var(--fp-shadow-sm)",
          }}
        >
          <div
            className="text-[22px] font-semibold tracking-[-0.02em]"
            style={{
              color:
                result.assessment === "match"
                  ? "var(--fp-success)"
                  : result.assessment === "no_match"
                    ? "var(--fp-error)"
                    : "var(--fp-text)",
            }}
          >
            {result.assessment === "match"
              ? "Likely the same person"
              : result.assessment === "no_match"
                ? "Different people"
                : "Inconclusive"}
          </div>
          <p
            className="mt-1.5 text-[14px]"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            {result.explanation}
          </p>

          <div
            className="mt-5 grid grid-cols-2 gap-4 pt-5"
            style={{ borderTop: "1px solid var(--fp-divider)" }}
          >
            <div>
              <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                Similarity score
              </div>
              <div
                className="mt-1 text-[20px] font-semibold tabular-nums"
                style={{ color: "var(--fp-text)" }}
              >
                {result.cosine_similarity.toFixed(3)}
              </div>
            </div>
            <div>
              <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                Distance
              </div>
              <div
                className="mt-1 text-[20px] font-semibold tabular-nums"
                style={{ color: "var(--fp-text)" }}
              >
                {result.euclidean_distance.toFixed(3)}
              </div>
            </div>
          </div>

          <p
            className="mt-4 text-[12px]"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            Based on a provisional academic similarity threshold ({result.thresholds.match}).
          </p>
        </section>
      )}
        </>
      )}
    </div>
  );
}
