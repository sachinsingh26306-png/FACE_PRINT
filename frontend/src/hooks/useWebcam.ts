import { useCallback, useEffect, useRef, useState } from "react";

export type CameraStatus = "idle" | "starting" | "active" | "denied" | "unavailable" | "error";

export interface UseWebcamOptions {
  width?: number;
  height?: number;
}

export function useWebcam({ width = 640, height = 480 }: UseWebcamOptions = {}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [status, setStatus] = useState<CameraStatus>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [videoSize, setVideoSize] = useState<{ width: number; height: number }>({
    width,
    height,
  });

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const cams = list.filter((d) => d.kind === "videoinput");
      setDevices(cams);
      setSelectedDeviceId((prev) => {
        if (prev && cams.some((c) => c.deviceId === prev)) return prev;
        return cams[0]?.deviceId ?? "";
      });
    } catch {
      // Ignore enumeration errors before permission grant
    }
  }, []);

  const stop = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setStatus("idle");
  }, []);

  const start = useCallback(
    async (deviceId?: string) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setStatus("unavailable");
        setErrorMessage("This browser does not support webcam access (getUserMedia).");
        return false;
      }

      stop();
      setStatus("starting");
      setErrorMessage(null);

      const targetDevice = deviceId ?? selectedDeviceId;
      const videoConstraints: MediaTrackConstraints = {
        width: { ideal: width },
        height: { ideal: height },
        facingMode: targetDevice ? undefined : "user",
        ...(targetDevice ? { deviceId: { exact: targetDevice } } : {}),
      };

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });
        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setVideoSize({
            width: videoRef.current.videoWidth || width,
            height: videoRef.current.videoHeight || height,
          });
        }

        const activeTrack = stream.getVideoTracks()[0];
        const settings = activeTrack?.getSettings();
        if (settings?.deviceId) {
          setSelectedDeviceId(settings.deviceId);
        }
        setStatus("active");
        void refreshDevices();
        return true;
      } catch (err) {
        stop();
        if (err instanceof DOMException) {
          if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
            setStatus("denied");
            setErrorMessage(
              "Camera permission was denied. Allow camera access in your browser settings and try again.",
            );
            return false;
          }
          if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
            setStatus("unavailable");
            setErrorMessage("No camera device was detected on this system.");
            return false;
          }
          if (err.name === "NotReadableError" || err.name === "TrackStartError") {
            setStatus("error");
            setErrorMessage("Camera is already in use by another application.");
            return false;
          }
        }
        setStatus("error");
        setErrorMessage(err instanceof Error ? err.message : "Failed to initialize camera.");
        return false;
      }
    },
    [height, refreshDevices, selectedDeviceId, stop, width],
  );

  const captureJpegBlob = useCallback(
    async (quality = 0.82): Promise<Blob | null> => {
      const video = videoRef.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
        return null;
      }
      if (!canvasRef.current) {
        canvasRef.current = document.createElement("canvas");
      }
      const canvas = canvasRef.current;
      const scale = Math.min(width / video.videoWidth, height / video.videoHeight, 1);
      const targetW = Math.max(64, Math.round(video.videoWidth * scale));
      const targetH = Math.max(64, Math.round(video.videoHeight * scale));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      // Draw RAW unmirrored frame so backend geometry matches uploaded images
      ctx.drawImage(video, 0, 0, targetW, targetH);

      return new Promise<Blob | null>((resolve) => {
        canvas.toBlob((blob) => resolve(blob), "image/jpeg", quality);
      });
    },
    [height, width],
  );

  useEffect(() => {
    void refreshDevices();
    return () => {
      if (streamRef.current) {
        for (const track of streamRef.current.getTracks()) {
          track.stop();
        }
        streamRef.current = null;
      }
    };
  }, [refreshDevices]);

  return {
    videoRef,
    status,
    errorMessage,
    devices,
    selectedDeviceId,
    setSelectedDeviceId,
    videoSize,
    start,
    stop,
    captureJpegBlob,
  };
}
