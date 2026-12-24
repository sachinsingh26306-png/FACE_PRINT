import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Camera, CheckCircle2, RotateCcw } from "lucide-react";
import { EnrollmentGuideRing } from "@/components/EnrollmentGuideRing";
import { useSystem } from "@/context/SystemContext";
import { useWebcam } from "@/hooks/useWebcam";
import {
  cancelEnrollment,
  getParticipant,
  getWsUrl,
  retryEnrollment,
  saveEnrollment,
  startEnrollment,
} from "@/services/api";
import type {
  EnrollmentFrameMessage,
  EnrollmentStateName,
  ParticipantDetail,
} from "@/types/api";

function friendlyInstruction(
  uiState: EnrollmentStateName,
  raw?: string | null,
): string {
  if (uiState === "CAMERA_INITIALIZING") return "Starting your camera...";
  if (uiState === "SAVING") return "Saving your profile...";
  if (uiState === "VALIDATING") return "Finishing up...";
  if (uiState === "COMPLETED") return "You're all set.";
  if (uiState === "CALIBRATING") return "Look straight ahead to begin.";
  if (!raw) return "Position your face inside the circle.";

  const map: Record<string, string> = {
    "Center your face": "Position your face inside the circle.",
    "Center your face inside the guide": "Position your face inside the circle.",
    "Look straight": "Look straight ahead.",
    "Look straight to calibrate": "Look straight ahead to begin.",
    "Slowly turn left": "Slowly turn your head left.",
    "Slowly turn right": "Slowly turn your head right.",
    "Look slightly upward": "Look slightly upward.",
    "Look slightly downward": "Look slightly downward.",
    "Turn slightly further left": "Turn a little further left.",
    "Turn slightly further right": "Turn a little further right.",
    "Turn slightly back toward center": "Turn slightly back toward the center.",
    "Look slightly further upward": "Lift your chin slightly.",
    "Look slightly further downward": "Lower your chin slightly.",
    "Raise your chin slightly": "Raise your chin slightly.",
    "Lower your chin slightly": "Lower your chin slightly.",
    "Only one face should be visible": "Make sure only one face is in view.",
    "Improve the lighting": "Move somewhere with softer, brighter lighting.",
    "Reduce glare or harsh lighting": "Move away from harsh direct light.",
    "Move slightly closer": "Move a little closer to the camera.",
    "Move slightly further back": "Move a little further back.",
    "Hold still": "Hold still for a moment.",
    "Hold still and face the camera": "Hold still and look toward the camera.",
    "Move slightly for variation": "Gently move your head a tiny bit.",
    "Return to center · Ready to save": "Finishing up...",
  };
  return map[raw] ?? raw;
}

export function ScannerPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const targetParticipantId = searchParams.get("participant");
  const { refresh: refreshSystem } = useSystem();

  const webcam = useWebcam({ width: 640, height: 480 });
  const wsRef = useRef<WebSocket | null>(null);
  const inFlightRef = useRef(false);
  const loopTimerRef = useRef<number | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const saveTriggeredRef = useRef(false);

  const [displayName, setDisplayName] = useState("");
  const [existingParticipant, setExistingParticipant] = useState<ParticipantDetail | null>(null);
  const [consentGiven, setConsentGiven] = useState(false);

  const [uiState, setUiState] = useState<EnrollmentStateName>("IDLE");
  const [telemetry, setTelemetry] = useState<EnrollmentFrameMessage | null>(null);
  const [completedParticipant, setCompletedParticipant] = useState<ParticipantDetail | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    if (!targetParticipantId) {
      setExistingParticipant(null);
      return;
    }
    void getParticipant(targetParticipantId)
      .then((detail) => {
        setExistingParticipant(detail);
        setDisplayName(detail.display_name);
      })
      .catch(() => {
        setErrorMessage("Could not load that profile right now.");
      });
  }, [targetParticipantId]);

  const stopStreaming = useCallback(() => {
    if (loopTimerRef.current !== null) {
      window.clearInterval(loopTimerRef.current);
      loopTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.onmessage = null;
      wsRef.current.close();
      wsRef.current = null;
    }
    inFlightRef.current = false;
  }, []);

  const cleanupSessionAndCamera = useCallback(
    async (cancelRemote = true) => {
      stopStreaming();
      webcam.stop();
      const sid = sessionIdRef.current;
      sessionIdRef.current = null;
      if (cancelRemote && sid) {
        try {
          await cancelEnrollment(sid);
        } catch {
          // Ignore teardown errors
        }
      }
    },
    [stopStreaming, webcam],
  );

  useEffect(() => {
    return () => {
      stopStreaming();
      const sid = sessionIdRef.current;
      if (sid && !saveTriggeredRef.current) {
        void cancelEnrollment(sid);
      }
      sessionIdRef.current = null;
    };
  }, [stopStreaming]);

  const finalizeEnrollment = useCallback(
    async (sid: string) => {
      if (saveTriggeredRef.current) return;
      saveTriggeredRef.current = true;
      stopStreaming();
      setUiState("SAVING");
      try {
        const res = await saveEnrollment(sid);
        sessionIdRef.current = null;
        setCompletedParticipant(res.participant);
        setUiState("COMPLETED");
        webcam.stop();
        void refreshSystem(false);
      } catch (err) {
        saveTriggeredRef.current = false;
        setUiState("ERROR");
        setErrorMessage(
          err instanceof Error ? err.message : "Could not save your profile. Please try again.",
        );
      }
    },
    [refreshSystem, stopStreaming, webcam],
  );

  const connectWebSocket = useCallback(
    (sid: string) => {
      stopStreaming();
      const ws = new WebSocket(getWsUrl(`/api/ws/enroll/${sid}`));
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onmessage = (event) => {
        inFlightRef.current = false;
        try {
          const data = JSON.parse(event.data as string) as EnrollmentFrameMessage;
          if (data.error) {
            setErrorMessage("Something went wrong while reading your camera.");
            setUiState("ERROR");
            stopStreaming();
            return;
          }
          setTelemetry(data);
          setUiState(data.state);

          if (data.ready_to_save && data.state === "VALIDATING") {
            void finalizeEnrollment(sid);
          }
        } catch {
          // Ignore malformed message
        }
      };

      ws.onerror = () => {
        inFlightRef.current = false;
        setErrorMessage("Unable to connect to the local Faceprint service.");
        setUiState("ERROR");
        stopStreaming();
      };

      ws.onclose = () => {
        inFlightRef.current = false;
      };

      loopTimerRef.current = window.setInterval(() => {
        if (ws.readyState !== WebSocket.OPEN || inFlightRef.current) return;
        inFlightRef.current = true;
        void webcam
          .captureJpegBlob(0.82)
          .then(async (blob) => {
            if (!blob || ws.readyState !== WebSocket.OPEN) {
              inFlightRef.current = false;
              return;
            }
            const buffer = await blob.arrayBuffer();
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(buffer);
            } else {
              inFlightRef.current = false;
            }
          })
          .catch(() => {
            inFlightRef.current = false;
          });
      }, 130);
    },
    [finalizeEnrollment, stopStreaming, webcam],
  );

  const handleStart = async () => {
    const trimmed = displayName.trim();
    if (!trimmed) {
      setErrorMessage("Please enter a name to continue.");
      return;
    }
    if (!consentGiven) {
      setErrorMessage("Please confirm that you agree to save your face profile locally.");
      return;
    }

    setErrorMessage(null);
    setCompletedParticipant(null);
    setTelemetry(null);
    saveTriggeredRef.current = false;
    setUiState("CAMERA_INITIALIZING");

    const cameraPromise = webcam.start();
    const sessionPromise = startEnrollment({
      display_name: existingParticipant ? undefined : trimmed,
      participant_id: existingParticipant?.id,
      consent_given: true,
    })
      .then((created) => ({ ok: true as const, created }))
      .catch((err) => ({ ok: false as const, err }));

    const [cameraOk, sessionRes] = await Promise.all([cameraPromise, sessionPromise]);

    if (!cameraOk) {
      if (sessionRes.ok) {
        void cancelEnrollment(sessionRes.created.session_id).catch(() => {});
      }
      setUiState("ERROR");
      return;
    }

    if (!sessionRes.ok) {
      webcam.stop();
      setUiState("ERROR");
      const err = sessionRes.err;
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Unable to start setup. Make sure Faceprint is running locally.",
      );
      return;
    }

    sessionIdRef.current = sessionRes.created.session_id;
    setUiState(sessionRes.created.state);
    connectWebSocket(sessionRes.created.session_id);
  };

  const handleRetry = async () => {
    setErrorMessage(null);
    saveTriggeredRef.current = false;
    if (sessionIdRef.current && webcam.status === "active") {
      try {
        await retryEnrollment(sessionIdRef.current);
        setTelemetry(null);
        setUiState("FACE_POSITIONING");
        if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
          connectWebSocket(sessionIdRef.current);
        }
        return;
      } catch {
        // Fall back to fresh start
      }
    }
    await cleanupSessionAndCamera(true);
    await handleStart();
  };

  const handleCancel = async () => {
    await cleanupSessionAndCamera(true);
    setTelemetry(null);
    setErrorMessage(null);
    setUiState("IDLE");
  };

  const isCapturing =
    uiState === "FACE_POSITIONING" ||
    uiState === "CALIBRATING" ||
    uiState === "CAPTURING_FRONT" ||
    uiState === "CAPTURING_LEFT" ||
    uiState === "CAPTURING_RIGHT" ||
    uiState === "CAPTURING_UP" ||
    uiState === "CAPTURING_DOWN" ||
    uiState === "VALIDATING" ||
    uiState === "SAVING";

  const progressRatio = telemetry?.progress_ratio ?? 0;

  return (
    <div className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col items-center justify-center px-5 py-10 sm:px-8">
      {/* Step 1 & 2: Name and consent */}
      {(uiState === "IDLE" || uiState === "CANCELLED" || uiState === "CONSENT_REQUIRED") && (
        <div className="w-full max-w-[440px]">
          <div className="text-center">
            <h1
              className="text-[32px] font-semibold tracking-[-0.025em]"
              style={{ color: "var(--fp-text)" }}
            >
              {existingParticipant
                ? `Update ${existingParticipant.display_name}`
                : "Add your face"}
            </h1>
            <p
              className="mt-2.5 text-[15px] leading-relaxed"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              We'll guide you through a few gentle head movements. No photos are saved.
            </p>
          </div>

          <div
            className="mt-8 space-y-5 rounded-[20px] p-6 sm:p-7"
            style={{
              backgroundColor: "var(--fp-surface)",
              border: "1px solid var(--fp-divider)",
              boxShadow: "var(--fp-shadow-sm)",
            }}
          >
            <div>
              <label
                htmlFor="fp-display-name"
                className="block text-[13px] font-medium"
                style={{ color: "var(--fp-text)" }}
              >
                Your name
              </label>
              <input
                id="fp-display-name"
                type="text"
                value={displayName}
                disabled={Boolean(existingParticipant)}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="Enter a name"
                maxLength={120}
                className="mt-2 h-12 w-full rounded-[12px] px-3.5 text-[15px] outline-none transition-colors disabled:opacity-60"
                style={{
                  backgroundColor: "var(--fp-bg)",
                  color: "var(--fp-text)",
                  border: "1px solid var(--fp-divider)",
                }}
              />
            </div>

            <label
              className="flex cursor-pointer items-start gap-3 rounded-[12px] p-3.5"
              style={{
                backgroundColor: "var(--fp-bg)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <input
                type="checkbox"
                checked={consentGiven}
                onChange={(e) => {
                  setConsentGiven(e.target.checked);
                  setErrorMessage(null);
                }}
                className="mt-0.5 h-4 w-4 accent-[#2859D9]"
              />
              <span
                className="text-[13px] leading-relaxed"
                style={{ color: "var(--fp-text-secondary)" }}
              >
                I agree to process my face locally on this computer. My data stays private
                and can be deleted at any time.
              </span>
            </label>

            {errorMessage && (
              <p className="text-[13px]" style={{ color: "var(--fp-error)" }}>
                {errorMessage}
              </p>
            )}

            <button
              type="button"
              onClick={() => void handleStart()}
              disabled={!displayName.trim() || !consentGiven}
              className="flex h-12 w-full items-center justify-center gap-2 rounded-[14px] text-[15px] font-medium transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45"
              style={{
                backgroundColor: "var(--fp-accent)",
                color: "var(--fp-accent-text)",
              }}
            >
              <Camera className="h-4 w-4" strokeWidth={1.9} />
              Continue
            </button>
          </div>
        </div>
      )}

      {/* Completed state */}
      {uiState === "COMPLETED" && completedParticipant && (
        <div className="w-full max-w-[420px] text-center">
          <div
            className="mx-auto flex h-16 w-16 items-center justify-center rounded-full"
            style={{
              backgroundColor: "var(--fp-success-bg)",
              color: "var(--fp-success)",
            }}
          >
            <CheckCircle2 className="h-8 w-8" strokeWidth={1.9} />
          </div>
          <h1
            className="mt-5 text-[32px] font-semibold tracking-[-0.025em]"
            style={{ color: "var(--fp-text)" }}
          >
            You're all set.
          </h1>
          <p
            className="mt-2 text-[15px]"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            {completedParticipant.display_name} has been saved privately on this computer.
          </p>
          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => navigate("/recognition")}
              className="h-12 rounded-[14px] px-6 text-[15px] font-medium transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--fp-accent)",
                color: "var(--fp-accent-text)",
              }}
            >
              Recognize a face
            </button>
            <button
              type="button"
              onClick={() => navigate("/")}
              className="h-12 rounded-[14px] px-6 text-[15px] font-medium"
              style={{
                backgroundColor: "var(--fp-surface)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              Done
            </button>
          </div>
        </div>
      )}

      {/* Calm focused camera capture experience */}
      {(isCapturing || uiState === "CAMERA_INITIALIZING" || uiState === "ERROR") && (
        <div className="flex w-full max-w-[680px] flex-col items-center gap-6">
          <div className="text-center">
            <h1
              className="text-[28px] font-semibold tracking-[-0.02em] sm:text-[32px]"
              style={{ color: "var(--fp-text)" }}
            >
              {uiState === "ERROR"
                ? "Let's try again"
                : friendlyInstruction(uiState, telemetry?.instruction)}
            </h1>
            {uiState === "ERROR" && (
              <p
                className="mt-2 text-[14px]"
                style={{ color: "var(--fp-text-secondary)" }}
              >
                {errorMessage ??
                  webcam.errorMessage ??
                  "Make sure your camera is connected and allowed in your browser."}
              </p>
            )}
          </div>

          {/* Centered rounded camera aperture */}
          <div
            className="relative aspect-[4/3] w-full max-w-[580px] overflow-hidden rounded-[24px]"
            style={{
              backgroundColor: "#111214",
              boxShadow: "var(--fp-shadow-md)",
            }}
          >
            <video
              ref={webcam.videoRef}
              playsInline
              muted
              className="h-full w-full -scale-x-100 object-cover"
            />

            {/* Subtle dark vignette around oval guide for focus */}
            {uiState !== "ERROR" && (
              <EnrollmentGuideRing
                state={uiState}
                activePose={telemetry?.active_pose ?? null}
                progressRatio={progressRatio}
              />
            )}

            {uiState === "ERROR" && webcam.status !== "active" && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#111214]/92 px-6 text-center text-[#F5F6F8]">
                <Camera className="h-8 w-8 opacity-75" strokeWidth={1.6} />
                <p className="mt-3 max-w-xs text-[14px] text-[#A1A7B2]">
                  {webcam.errorMessage ?? errorMessage ?? "Camera unavailable."}
                </p>
              </div>
            )}
          </div>

          {/* Calm understated actions */}
          <div className="flex flex-wrap items-center justify-center gap-4">
            {webcam.devices.length > 1 && (
              <select
                value={webcam.selectedDeviceId}
                onChange={(e) => void webcam.start(e.target.value)}
                aria-label="Choose camera"
                className="h-10 rounded-[10px] px-3 text-[13px] outline-none"
                style={{
                  backgroundColor: "var(--fp-surface)",
                  color: "var(--fp-text)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                {webcam.devices.map((d, i) => (
                  <option key={d.deviceId} value={d.deviceId}>
                    {d.label || `Camera ${i + 1}`}
                  </option>
                ))}
              </select>
            )}

            {uiState === "ERROR" && (
              <button
                type="button"
                onClick={() => void handleRetry()}
                className="inline-flex h-10 items-center gap-2 rounded-[12px] px-5 text-[14px] font-medium"
                style={{
                  backgroundColor: "var(--fp-accent)",
                  color: "var(--fp-accent-text)",
                }}
              >
                <RotateCcw className="h-4 w-4" />
                Try again
              </button>
            )}

            <button
              type="button"
              onClick={() => void handleCancel()}
              className="h-10 px-4 text-[14px] font-medium transition-opacity hover:opacity-75"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
