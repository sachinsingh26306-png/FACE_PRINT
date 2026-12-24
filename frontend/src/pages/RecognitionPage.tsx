import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Camera, CameraOff } from "lucide-react";
import { FaceOverlayCanvas } from "@/components/FaceOverlayCanvas";
import { useWebcam } from "@/hooks/useWebcam";
import { getWsUrl } from "@/services/api";
import type { RecognitionFrameMessage } from "@/types/api";

export function RecognitionPage() {
  const webcam = useWebcam({ width: 640, height: 480 });
  const wsRef = useRef<WebSocket | null>(null);
  const inFlightRef = useRef(false);
  const timerRef = useRef<number | null>(null);

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<RecognitionFrameMessage | null>(null);
  const [streamError, setStreamError] = useState<string | null>(null);

  const stopAll = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.onmessage = null;
      wsRef.current.close();
      wsRef.current = null;
    }
    inFlightRef.current = false;
    webcam.stop();
    setRunning(false);
  }, [webcam]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      if (wsRef.current) {
        wsRef.current.onopen = null;
        wsRef.current.onclose = null;
        wsRef.current.onerror = null;
        wsRef.current.onmessage = null;
        wsRef.current.close();
        wsRef.current = null;
      }
      inFlightRef.current = false;
    };
  }, []);

  const sendFrameIfReady = useCallback(() => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || inFlightRef.current) return;
    inFlightRef.current = true;
    void webcam
      .captureJpegBlob(0.8)
      .then(async (blob) => {
        if (!blob || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
          inFlightRef.current = false;
          return;
        }
        const buf = await blob.arrayBuffer();
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(buf);
        } else {
          inFlightRef.current = false;
        }
      })
      .catch(() => {
        inFlightRef.current = false;
      });
  }, [webcam]);

  const handleStart = async () => {
    setStreamError(null);
    setResult(null);

    // Connect WebSocket in parallel with camera permission/init to reduce time-to-first-result
    const ws = new WebSocket(getWsUrl("/api/ws/recognize"));
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onmessage = (event) => {
      inFlightRef.current = false;
      try {
        const msg = JSON.parse(event.data as string) as RecognitionFrameMessage;
        if (msg.error) {
          setStreamError("Unable to process the camera frame.");
          return;
        }
        setResult(msg);
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onerror = () => {
      inFlightRef.current = false;
      setStreamError("Unable to reach the local Faceprint service.");
    };

    ws.onclose = () => {
      inFlightRef.current = false;
    };

    ws.onopen = () => {
      sendFrameIfReady();
    };

    const ok = await webcam.start();
    if (!ok) {
      if (wsRef.current === ws) {
        ws.onopen = null;
        ws.onclose = null;
        ws.onerror = null;
        ws.onmessage = null;
        ws.close();
        wsRef.current = null;
      }
      return;
    }

    setRunning(true);
    sendFrameIfReady();
    timerRef.current = window.setInterval(sendFrameIfReady, 160);
  };

  const match = result?.match;
  const overlayTone =
    match?.status === "matched"
      ? "success"
      : match?.status === "unknown" || result?.status === "multiple_faces"
        ? "error"
        : "accent";

  const headline = (() => {
    if (!running) return "Recognize a face";
    if (!result) return "Looking for a face...";
    switch (result.status) {
      case "matched":
        return match?.display_name ?? "Match found";
      case "stabilizing":
        return "Confirming...";
      case "unknown":
        return "Unrecognized face";
      case "ambiguous":
        return "Unable to decide";
      case "empty_database":
        return "No saved faces yet";
      case "multiple_faces":
        return "Multiple faces in view";
      case "poor_quality":
        return "Adjust lighting or hold still";
      case "no_face":
        return "Position your face in view";
      default:
        return "Ready";
    }
  })();

  const subline = (() => {
    if (streamError) return streamError;
    if (!running) return "Turn on your camera to match against your saved profiles.";
    if (!result) return "Waiting for the first frame...";
    if (result.status === "matched" && match?.similarity != null) {
      return `Similarity score: ${match.similarity.toFixed(2)} (academic prototype)`;
    }
    if (result.status === "stabilizing") {
      return "Hold still while confirming the match.";
    }
    if (result.status === "poor_quality") {
      return result.message || "Move into softer lighting and face the camera.";
    }
    if (result.status === "no_face") {
      return "Make sure your face is visible and well lit.";
    }
    if (result.status === "ambiguous") {
      return "More than one saved profile looked similar. Try better lighting.";
    }
    if (result.status === "empty_database") {
      return "Add your face first so Faceprint can recognize you.";
    }
    if (result.status === "unknown" && match?.similarity != null) {
      return `No saved profile matched closely (score: ${match.similarity.toFixed(2)}).`;
    }
    if (result.status === "multiple_faces") {
      return "Keep only one person in front of the camera.";
    }
    return result.message || "Ready.";
  })();

  return (
    <div className="mx-auto flex w-full max-w-[920px] flex-1 flex-col items-center justify-center px-5 py-10 sm:px-8">
      <div className="mb-6 text-center">
        <h1
          className="text-[30px] font-semibold tracking-[-0.025em] sm:text-[34px]"
          style={{
            color:
              match?.status === "matched"
                ? "var(--fp-success)"
                : match?.status === "unknown"
                  ? "var(--fp-error)"
                  : "var(--fp-text)",
          }}
        >
          {headline}
        </h1>
        <p
          className="mt-2 text-[15px]"
          style={{ color: "var(--fp-text-secondary)" }}
        >
          {subline}
        </p>
      </div>

      {/* Dominant rounded camera frame */}
      <div
        className="relative aspect-[4/3] w-full max-w-[680px] overflow-hidden rounded-[24px]"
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

        {running && (
          <FaceOverlayCanvas
            faces={result?.faces}
            landmarks={null}
            mirrored
            showLandmarks={false}
            showBbox
            tone={overlayTone}
          />
        )}

        {!running && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#111214]/90 px-6 text-center">
            <div
              className="flex h-14 w-14 items-center justify-center rounded-full"
              style={{ backgroundColor: "rgba(255,255,255,0.08)", color: "#F5F6F8" }}
            >
              <Camera className="h-6 w-6" strokeWidth={1.7} />
            </div>
            {webcam.errorMessage && (
              <p className="mt-3 max-w-xs text-[14px] text-[#F07373]">
                {webcam.errorMessage}
              </p>
            )}
            <button
              type="button"
              onClick={() => void handleStart()}
              className="mt-5 h-12 rounded-[14px] px-6 text-[15px] font-medium transition-opacity hover:opacity-90"
              style={{
                backgroundColor: "var(--fp-accent)",
                color: "var(--fp-accent-text)",
              }}
            >
              Start camera
            </button>
          </div>
        )}
      </div>

      {/* Calm controls */}
      <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
        {running && (
          <button
            type="button"
            onClick={stopAll}
            className="inline-flex h-11 items-center gap-2 rounded-[14px] px-5 text-[14px] font-medium transition-colors"
            style={{
              backgroundColor: "var(--fp-surface)",
              color: "var(--fp-text)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            <CameraOff className="h-4 w-4" strokeWidth={1.75} />
            Stop camera
          </button>
        )}

        {result?.status === "empty_database" && (
          <Link
            to="/scanner"
            className="inline-flex h-11 items-center rounded-[14px] px-5 text-[14px] font-medium"
            style={{
              backgroundColor: "var(--fp-accent)",
              color: "var(--fp-accent-text)",
            }}
          >
            Add your face
          </Link>
        )}

        {webcam.devices.length > 1 && (
          <select
            value={webcam.selectedDeviceId}
            onChange={(e) => {
              webcam.setSelectedDeviceId(e.target.value);
              if (running) void webcam.start(e.target.value);
            }}
            aria-label="Choose camera"
            className="h-11 rounded-[12px] px-3 text-[13px] outline-none"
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
      </div>
    </div>
  );
}
