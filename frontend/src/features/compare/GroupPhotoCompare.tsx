import { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";
import {
  Camera,
  ChevronDown,
  ChevronUp,
  RotateCcw,
  Upload,
  User,
  Users,
} from "lucide-react";
import { useWebcam } from "@/hooks/useWebcam";
import { compareGroupPhoto } from "@/services/api";
import type { ParticipantSummary } from "@/types/api";
import type { GroupPhotoCompareResult, GroupPhotoFaceResult } from "@/types/research";

type ReferenceMode = "profile" | "upload" | "webcam";

const QUALITY_LABELS: Record<string, string> = {
  small_face: "Small face",
  very_small: "Very small face",
  blurry: "Blurry",
  dark: "Dark",
  overexposed: "Overexposed",
};

interface ImgDisplayRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

function computeContainedRect(
  containerW: number,
  containerH: number,
  naturalW: number,
  naturalH: number,
): ImgDisplayRect {
  if (containerW <= 0 || containerH <= 0 || naturalW <= 0 || naturalH <= 0) {
    return { left: 0, top: 0, width: containerW, height: containerH };
  }
  const containerRatio = containerW / containerH;
  const imgRatio = naturalW / naturalH;
  if (imgRatio > containerRatio) {
    const width = containerW;
    const height = width / imgRatio;
    return { left: 0, top: (containerH - height) / 2, width, height };
  }
  const height = containerH;
  const width = height * imgRatio;
  return { left: (containerW - width) / 2, top: 0, width, height };
}

function boxStyleForStatus(status: GroupPhotoFaceResult["status"]) {
  if (status === "matched") {
    return {
      borderColor: "var(--fp-success)",
      backgroundColor: "rgba(24, 118, 91, 0.14)",
      badgeBg: "var(--fp-success)",
      badgeText: "#FFFFFF",
    };
  }
  if (status === "uncertain") {
    return {
      borderColor: "#D97706",
      backgroundColor: "rgba(217, 119, 6, 0.14)",
      badgeBg: "#D97706",
      badgeText: "#FFFFFF",
    };
  }
  return {
    borderColor: "rgba(255, 255, 255, 0.65)",
    backgroundColor: "transparent",
    badgeBg: "rgba(17, 18, 20, 0.72)",
    badgeText: "#F5F6F8",
  };
}

export function GroupPhotoCompare({ participants }: { participants: ParticipantSummary[] }) {
  const webcam = useWebcam({ width: 640, height: 480 });
  const containerRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [refMode, setRefMode] = useState<ReferenceMode>(
    participants.length > 0 ? "profile" : "upload",
  );
  const [participantId, setParticipantId] = useState("");
  const [refFile, setRefFile] = useState<Blob | null>(null);
  const [refPreviewUrl, setRefPreviewUrl] = useState<string | null>(null);
  const [webcamOpen, setWebcamOpen] = useState(false);

  const [groupFile, setGroupFile] = useState<Blob | null>(null);
  const [groupPreviewUrl, setGroupPreviewUrl] = useState<string | null>(null);
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [displayRect, setDisplayRect] = useState<ImgDisplayRect>({
    left: 0,
    top: 0,
    width: 0,
    height: 0,
  });

  const [result, setResult] = useState<GroupPhotoCompareResult | null>(null);
  const [rankingOpen, setRankingOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const updateRect = useCallback(() => {
    const el = containerRef.current;
    if (!el || naturalSize.w === 0 || naturalSize.h === 0) return;
    setDisplayRect(computeContainedRect(el.clientWidth, el.clientHeight, naturalSize.w, naturalSize.h));
  }, [naturalSize]);

  useEffect(() => {
    updateRect();
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => updateRect());
    ro.observe(el);
    return () => ro.disconnect();
  }, [updateRect]);

  useEffect(() => {
    return () => {
      if (refPreviewUrl) URL.revokeObjectURL(refPreviewUrl);
      if (groupPreviewUrl) URL.revokeObjectURL(groupPreviewUrl);
    };
  }, [refPreviewUrl, groupPreviewUrl]);

  const handleRefFile = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (refPreviewUrl) URL.revokeObjectURL(refPreviewUrl);
    setRefMode("upload");
    setRefFile(f);
    setRefPreviewUrl(URL.createObjectURL(f));
    setParticipantId("");
    setResult(null);
    setError(null);
  };

  const handleGroupFile = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (groupPreviewUrl) URL.revokeObjectURL(groupPreviewUrl);
    setGroupFile(f);
    setGroupPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
    setRankingOpen(false);
  };

  const openWebcam = async () => {
    setWebcamOpen(true);
    await webcam.start();
  };

  const captureRef = async () => {
    const blob = await webcam.captureJpegBlob(0.88);
    if (!blob) return;
    if (refPreviewUrl) URL.revokeObjectURL(refPreviewUrl);
    setRefMode("webcam");
    setRefFile(blob);
    setRefPreviewUrl(URL.createObjectURL(blob));
    setParticipantId("");
    webcam.stop();
    setWebcamOpen(false);
    setResult(null);
  };

  const closeWebcam = () => {
    webcam.stop();
    setWebcamOpen(false);
  };

  const refReady =
    (refMode === "profile" && Boolean(participantId)) ||
    (refMode !== "profile" && Boolean(refFile));
  const ready = refReady && Boolean(groupFile);

  const runSearch = async () => {
    if (!ready || !groupFile) return;
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("group_image", groupFile, "group_photo.jpg");
      if (refMode === "profile") {
        form.append("participant_id", participantId);
      } else if (refFile) {
        form.append("reference_image", refFile, "reference.jpg");
      }
      const res = await compareGroupPhoto(form);
      setResult(res);
      setRankingOpen(res.overall_status === "ambiguous" || res.overall_status === "uncertain");
      updateRect();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not analyze the group photo.");
      setResult(null);
    } finally {
      setBusy(false);
    }
  };

  const resetAll = () => {
    closeWebcam();
    if (refPreviewUrl) URL.revokeObjectURL(refPreviewUrl);
    if (groupPreviewUrl) URL.revokeObjectURL(groupPreviewUrl);
    setRefFile(null);
    setRefPreviewUrl(null);
    setParticipantId("");
    setGroupFile(null);
    setGroupPreviewUrl(null);
    setNaturalSize({ w: 0, h: 0 });
    setResult(null);
    setError(null);
    setRankingOpen(false);
  };

  const statusColor =
    result?.overall_status === "matched"
      ? "var(--fp-success)"
      : result?.overall_status === "ambiguous" || result?.overall_status === "uncertain"
        ? "#D97706"
        : "var(--fp-text)";

  return (
    <div className="mt-8 space-y-6">
      {/* Webcam capture modal for reference */}
      {webcamOpen && (
        <div
          className="mx-auto w-full max-w-[500px] rounded-[20px] p-4"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
            boxShadow: "var(--fp-shadow-md)",
          }}
        >
          <div className="mb-3 flex items-center justify-between">
            <span className="text-[14px] font-medium" style={{ color: "var(--fp-text)" }}>
              Capture reference face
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
              onClick={() => void captureRef()}
              disabled={webcam.status !== "active"}
              className="inline-flex h-10 items-center gap-2 rounded-[12px] px-5 text-[14px] font-medium disabled:opacity-45"
              style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
            >
              <Camera className="h-4 w-4" />
              Take photo
            </button>
          </div>
        </div>
      )}

      {/* Main layout: dominant group photo + compact reference panel */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Compact Reference Selector */}
        <div className="flex flex-col gap-3 lg:col-span-4">
          <div className="flex items-center justify-between gap-2 px-1">
            <span className="text-[14px] font-medium" style={{ color: "var(--fp-text)" }}>
              Reference face
            </span>
            <div
              className="inline-flex rounded-[10px] p-0.5"
              style={{ backgroundColor: "var(--fp-surface-muted)" }}
            >
              {(
                [
                  { id: "profile", label: "Profile" },
                  { id: "upload", label: "Photo" },
                  { id: "webcam", label: "Camera" },
                ] as { id: ReferenceMode; label: string }[]
              ).map(({ id, label }) => {
                const active = refMode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      if (id === "webcam") {
                        void openWebcam();
                      } else {
                        setRefMode(id);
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
            className="relative flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-[20px] p-4"
            style={{
              backgroundColor: "var(--fp-surface)",
              border: "1px solid var(--fp-divider)",
              boxShadow: "var(--fp-shadow-sm)",
            }}
          >
            {refMode === "profile" ? (
              <div className="w-full max-w-[260px] text-center">
                <div
                  className="mx-auto flex h-11 w-11 items-center justify-center rounded-full"
                  style={{
                    backgroundColor: "var(--fp-selected-bg)",
                    color: "var(--fp-accent)",
                  }}
                >
                  <User className="h-5 w-5" strokeWidth={1.75} />
                </div>
                <select
                  value={participantId}
                  onChange={(e) => {
                    setParticipantId(e.target.value);
                    setResult(null);
                  }}
                  aria-label="Choose enrolled reference profile"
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
                  <p className="mt-2.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                    No saved profiles in this database yet.
                  </p>
                )}
              </div>
            ) : refPreviewUrl ? (
              <>
                <img
                  src={refPreviewUrl}
                  alt="Reference face"
                  className="h-full w-full rounded-[12px] object-contain"
                />
                <label
                  className="absolute bottom-3 right-3 cursor-pointer rounded-[10px] px-3 py-1.5 text-[12px] font-medium backdrop-blur-md"
                  style={{ backgroundColor: "rgba(17, 18, 20, 0.72)", color: "#FFFFFF" }}
                >
                  Replace
                  <input type="file" accept="image/*" onChange={handleRefFile} className="hidden" />
                </label>
              </>
            ) : (
              <label className="flex cursor-pointer flex-col items-center justify-center text-center">
                <div
                  className="flex h-11 w-11 items-center justify-center rounded-full"
                  style={{
                    backgroundColor: "var(--fp-surface-muted)",
                    color: "var(--fp-text-secondary)",
                  }}
                >
                  <Upload className="h-5 w-5" strokeWidth={1.7} />
                </div>
                <span className="mt-3 text-[14px] font-medium" style={{ color: "var(--fp-text)" }}>
                  Upload reference photo
                </span>
                <span className="mt-1 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  One clear face recommended
                </span>
                <input type="file" accept="image/*" onChange={handleRefFile} className="hidden" />
              </label>
            )}
          </div>

          <div className="flex flex-col gap-2.5 pt-1">
            <button
              type="button"
              onClick={() => void runSearch()}
              disabled={!ready || busy}
              className="h-12 w-full rounded-[14px] text-[15px] font-medium transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45"
              style={{
                backgroundColor: "var(--fp-accent)",
                color: "var(--fp-accent-text)",
                boxShadow: "var(--fp-shadow-sm)",
              }}
            >
              {busy ? "Analyzing group photo..." : "Find in group photo"}
            </button>
            {(refReady || groupFile || result) && (
              <button
                type="button"
                onClick={resetAll}
                className="inline-flex h-10 w-full items-center justify-center gap-2 rounded-[12px] text-[13px] font-medium"
                style={{
                  backgroundColor: "var(--fp-surface)",
                  color: "var(--fp-text-secondary)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Start over
              </button>
            )}
          </div>
          {error && (
            <p className="text-[13px]" style={{ color: "var(--fp-error)" }}>
              {error}
            </p>
          )}
        </div>

        {/* Dominant Group Photograph Viewer */}
        <div className="flex flex-col gap-3 lg:col-span-8">
          <div className="flex items-center justify-between px-1">
            <span className="text-[14px] font-medium" style={{ color: "var(--fp-text)" }}>
              Group photograph
            </span>
            {groupPreviewUrl && (
              <label
                className="cursor-pointer text-[13px] font-medium transition-opacity hover:opacity-80"
                style={{ color: "var(--fp-accent)" }}
              >
                Replace photo
                <input type="file" accept="image/*" onChange={handleGroupFile} className="hidden" />
              </label>
            )}
          </div>

          <div
            ref={containerRef}
            className="relative flex min-h-[360px] w-full items-center justify-center overflow-hidden rounded-[20px] sm:min-h-[440px]"
            style={{
              backgroundColor: groupPreviewUrl ? "#111214" : "var(--fp-surface)",
              border: "1px solid var(--fp-divider)",
              boxShadow: "var(--fp-shadow-sm)",
            }}
          >
            {groupPreviewUrl ? (
              <>
                <img
                  ref={imgRef}
                  src={groupPreviewUrl}
                  alt="Group photograph"
                  onLoad={(e) => {
                    const img = e.currentTarget;
                    setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
                    const el = containerRef.current;
                    if (el) {
                      setDisplayRect(
                        computeContainedRect(
                          el.clientWidth,
                          el.clientHeight,
                          img.naturalWidth,
                          img.naturalHeight,
                        ),
                      );
                    }
                  }}
                  className="max-h-[540px] w-full object-contain"
                />

                {/* Aspect-ratio-aligned bounding box overlay */}
                {result && result.faces.length > 0 && displayRect.width > 0 && (
                  <div
                    className="pointer-events-none absolute"
                    style={{
                      left: `${displayRect.left}px`,
                      top: `${displayRect.top}px`,
                      width: `${displayRect.width}px`,
                      height: `${displayRect.height}px`,
                    }}
                  >
                    {result.faces.map((face) => {
                      const style = boxStyleForStatus(face.status);
                      return (
                        <div
                          key={face.face_number}
                          className="absolute rounded-[8px] border-2 transition-all duration-150"
                          style={{
                            left: `${face.normalized_bbox.x * 100}%`,
                            top: `${face.normalized_bbox.y * 100}%`,
                            width: `${face.normalized_bbox.width * 100}%`,
                            height: `${face.normalized_bbox.height * 100}%`,
                            borderColor: style.borderColor,
                            backgroundColor: style.backgroundColor,
                          }}
                        >
                          <span
                            className="absolute -top-6 left-0 whitespace-nowrap rounded-[6px] px-1.5 py-0.5 text-[11px] font-medium"
                            style={{
                              backgroundColor: style.badgeBg,
                              color: style.badgeText,
                            }}
                          >
                            {face.status === "matched"
                              ? `Match · Face ${face.face_number}`
                              : face.status === "uncertain"
                                ? `Uncertain · Face ${face.face_number}`
                                : `Face ${face.face_number}`}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </>
            ) : (
              <label className="flex cursor-pointer flex-col items-center justify-center px-6 py-12 text-center">
                <div
                  className="flex h-14 w-14 items-center justify-center rounded-full"
                  style={{
                    backgroundColor: "var(--fp-surface-muted)",
                    color: "var(--fp-text-secondary)",
                  }}
                >
                  <Users className="h-6 w-6" strokeWidth={1.65} />
                </div>
                <span className="mt-4 text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
                  Choose a group photograph
                </span>
                <span
                  className="mt-1 max-w-xs text-[13px]"
                  style={{ color: "var(--fp-text-secondary)" }}
                >
                  Processed locally in memory. Photographs are never stored.
                </span>
                <input type="file" accept="image/*" onChange={handleGroupFile} className="hidden" />
              </label>
            )}
          </div>
        </div>
      </div>

      {/* Results Summary & Expandable Similarity Ranking */}
      {result && (
        <section
          className="rounded-[20px] p-6"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
            boxShadow: "var(--fp-shadow-sm)",
          }}
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div
                className="text-[20px] font-semibold tracking-[-0.02em]"
                style={{ color: statusColor }}
              >
                {result.overall_label}
              </div>
              <p className="mt-1 text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
                {result.explanation}
              </p>
            </div>

            <div className="flex flex-wrap gap-6 text-right">
              <div>
                <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Detected faces
                </div>
                <div className="mt-0.5 text-[18px] font-semibold tabular-nums">
                  {result.face_count}
                </div>
              </div>
              <div>
                <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Best similarity
                </div>
                <div className="mt-0.5 text-[18px] font-semibold tabular-nums">
                  {result.best_similarity !== null ? result.best_similarity.toFixed(3) : "—"}
                </div>
              </div>
              <div>
                <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Processing time
                </div>
                <div className="mt-0.5 text-[18px] font-semibold tabular-nums">
                  {result.latency_ms.toFixed(0)} ms
                </div>
              </div>
            </div>
          </div>

          {result.quality_warnings.length > 0 && (
            <p className="mt-3 text-[13px]" style={{ color: "#B45309" }}>
              Photo quality notes:{" "}
              {result.quality_warnings.map((w) => QUALITY_LABELS[w] ?? w).join(", ")}.
            </p>
          )}

          {result.faces.length > 0 && (
            <div className="mt-4 pt-4" style={{ borderTop: "1px solid var(--fp-divider)" }}>
              <button
                type="button"
                onClick={() => setRankingOpen((v) => !v)}
                className="flex items-center gap-1.5 text-[13px] font-medium"
                style={{ color: "var(--fp-accent)" }}
              >
                {rankingOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                {rankingOpen ? "Hide similarity ranking" : "Show anonymous similarity ranking"}
              </button>

              {rankingOpen && (
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-[13px]">
                    <thead>
                      <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                        <th className="py-2 pr-4 font-medium">Face</th>
                        <th className="py-2 pr-4 font-medium">Status</th>
                        <th className="py-2 pr-4 font-medium">Cosine similarity</th>
                        <th className="py-2 pr-4 font-medium">Euclidean distance</th>
                        <th className="py-2 pr-4 font-medium">Detection</th>
                        <th className="py-2 font-medium">Quality</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.faces.map((f) => (
                        <tr
                          key={f.face_number}
                          style={{ borderBottom: "1px solid var(--fp-divider)" }}
                        >
                          <td className="py-2 pr-4 font-medium">Face {f.face_number}</td>
                          <td
                            className="py-2 pr-4 capitalize"
                            style={{
                              color:
                                f.status === "matched"
                                  ? "var(--fp-success)"
                                  : f.status === "uncertain"
                                    ? "#D97706"
                                    : "var(--fp-text-secondary)",
                            }}
                          >
                            {f.status === "matched"
                              ? "Reliable match"
                              : f.status === "uncertain"
                                ? "Uncertain"
                                : "Other face"}
                          </td>
                          <td className="py-2 pr-4 tabular-nums">{f.cosine_similarity.toFixed(4)}</td>
                          <td className="py-2 pr-4 tabular-nums">{f.euclidean_distance.toFixed(4)}</td>
                          <td className="py-2 pr-4 tabular-nums">{f.detection_score.toFixed(3)}</td>
                          <td className="py-2" style={{ color: "var(--fp-text-secondary)" }}>
                            {f.quality_flag ? QUALITY_LABELS[f.quality_flag] ?? f.quality_flag : "Clear"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          <p className="mt-4 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            {result.note} Provisional thresholds: match ≥ {result.thresholds.reliable_match},
            uncertain band {result.thresholds.uncertain_low}–{result.thresholds.reliable_match},
            ambiguity margin {result.thresholds.ambiguous_margin}.
          </p>
        </section>
      )}
    </div>
  );
}
