import { useEffect, useState } from "react";
import {
  Camera,
  ChevronDown,
  Monitor,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
} from "lucide-react";
import { FaceprintLogo } from "@/components/FaceprintLogo";
import { ParticipantManager } from "@/components/ParticipantManager";
import { useSystem } from "@/context/SystemContext";
import { useTheme, type ThemePreference } from "@/context/ThemeContext";

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function SettingsPage() {
  const { preference, setPreference } = useTheme();
  const { connection, system, models, isRefreshing, refresh } = useSystem();
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);

  useEffect(() => {
    if (!system || !models) {
      void refresh(false);
    }
    // Load diagnostics on demand when entering Settings
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    void navigator.mediaDevices
      .enumerateDevices()
      .then((list) => setCameras(list.filter((d) => d.kind === "videoinput")))
      .catch(() => {});
  }, []);

  const themeOptions: { id: ThemePreference; label: string; icon: typeof Sun }[] = [
    { id: "light", label: "Light", icon: Sun },
    { id: "dark", label: "Dark", icon: Moon },
    { id: "system", label: "System", icon: Monitor },
  ];

  return (
    <div className="mx-auto w-full max-w-[780px] space-y-10 px-5 py-10 sm:px-8 lg:py-12">
      <div>
        <h1
          className="text-[32px] font-semibold tracking-[-0.025em]"
          style={{ color: "var(--fp-text)" }}
        >
          Settings
        </h1>
        <p
          className="mt-1.5 text-[15px]"
          style={{ color: "var(--fp-text-secondary)" }}
        >
          Personalize appearance, manage saved profiles and review privacy details.
        </p>
      </div>

      {/* Appearance */}
      <section className="space-y-3">
        <h2
          className="text-[18px] font-semibold tracking-[-0.015em]"
          style={{ color: "var(--fp-text)" }}
        >
          Appearance
        </h2>
        <div
          className="flex flex-wrap items-center justify-between gap-4 rounded-[18px] p-5"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div>
            <div className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
              Theme
            </div>
            <p className="mt-0.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
              Choose how Faceprint looks on your display.
            </p>
          </div>
          <div
            className="inline-flex rounded-[12px] p-1"
            style={{ backgroundColor: "var(--fp-surface-muted)" }}
          >
            {themeOptions.map(({ id, label, icon: Icon }) => {
              const active = preference === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setPreference(id)}
                  className="inline-flex h-9 items-center gap-1.5 rounded-[9px] px-3.5 text-[13px] font-medium transition-colors"
                  style={{
                    backgroundColor: active ? "var(--fp-surface)" : "transparent",
                    color: active ? "var(--fp-text)" : "var(--fp-text-secondary)",
                    boxShadow: active ? "var(--fp-shadow-sm)" : "none",
                  }}
                >
                  <Icon className="h-3.5 w-3.5" strokeWidth={1.8} />
                  {label}
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* Camera */}
      <section className="space-y-3">
        <h2
          className="text-[18px] font-semibold tracking-[-0.015em]"
          style={{ color: "var(--fp-text)" }}
        >
          Camera
        </h2>
        <div
          className="flex items-center gap-3.5 rounded-[18px] p-5"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full"
            style={{
              backgroundColor: "var(--fp-selected-bg)",
              color: "var(--fp-accent)",
            }}
          >
            <Camera className="h-5 w-5" strokeWidth={1.7} />
          </div>
          <div className="min-w-0">
            <div className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
              {cameras.length === 0
                ? "No camera detected yet"
                : `${cameras.length} ${cameras.length === 1 ? "camera" : "cameras"} available`}
            </div>
            <p className="mt-0.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
              {cameras.length === 0
                ? "Browser camera access is requested only when you start scanning or recognizing."
                : cameras.map((c, i) => c.label || `Camera ${i + 1}`).join(" · ")}
            </p>
          </div>
        </div>
      </section>

      {/* Participants */}
      <section id="participants" className="space-y-3">
        <h2
          className="text-[18px] font-semibold tracking-[-0.015em]"
          style={{ color: "var(--fp-text)" }}
        >
          Participants
        </h2>
        <ParticipantManager onChanged={() => void refresh(false)} />
      </section>

      {/* Privacy */}
      <section className="space-y-3">
        <h2
          className="text-[18px] font-semibold tracking-[-0.015em]"
          style={{ color: "var(--fp-text)" }}
        >
          Privacy
        </h2>
        <div
          className="flex items-start gap-3.5 rounded-[18px] p-5"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div
            className="mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-full"
            style={{
              backgroundColor: "var(--fp-success-bg)",
              color: "var(--fp-success)",
            }}
          >
            <ShieldCheck className="h-5 w-5" strokeWidth={1.75} />
          </div>
          <div>
            <div className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
              Your facial data stays on this computer
            </div>
            <p
              className="mt-1 text-[14px] leading-relaxed"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Faceprint processes everything locally without cloud services or paid APIs.
              Enrollment never saves raw photos, and biometric records are stored outside
              OneDrive so they are not synced automatically. You can delete any profile
              and its associated data above at any time.
            </p>
          </div>
        </div>
      </section>

      {/* Advanced (expandable technical diagnostics moved cleanly out of the homepage) */}
      <section className="space-y-3">
        <h2
          className="text-[18px] font-semibold tracking-[-0.015em]"
          style={{ color: "var(--fp-text)" }}
        >
          Advanced
        </h2>
        <div
          className="overflow-hidden rounded-[18px]"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <button
            type="button"
            onClick={() => setAdvancedOpen((v) => !v)}
            aria-expanded={advancedOpen}
            className="flex w-full items-center justify-between px-5 py-4 text-left"
          >
            <div>
              <div className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
                System information and diagnostics
              </div>
              <p className="mt-0.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
                Backend connection, models, database status, hardware and dependencies.
              </p>
            </div>
            <ChevronDown
              className={`h-5 w-5 shrink-0 transition-transform duration-200 ${
                advancedOpen ? "rotate-180" : ""
              }`}
              style={{ color: "var(--fp-text-secondary)" }}
            />
          </button>

          {advancedOpen && (
            <div
              className="space-y-6 px-5 pb-6 pt-4"
              style={{ borderTop: "1px solid var(--fp-divider)" }}
            >
              <div className="flex items-center justify-between">
                <span
                  className="text-[13px] font-medium"
                  style={{
                    color:
                      connection === "online"
                        ? "var(--fp-success)"
                        : connection === "offline"
                          ? "var(--fp-error)"
                          : "var(--fp-text-secondary)",
                  }}
                >
                  Backend service:{" "}
                  {connection === "online"
                    ? "Connected"
                    : connection === "degraded"
                      ? "Degraded"
                      : connection === "offline"
                        ? "Offline"
                        : "Checking..."}
                </span>
                <button
                  type="button"
                  onClick={() => void refresh(true)}
                  disabled={isRefreshing}
                  className="inline-flex h-8 items-center gap-1.5 rounded-[10px] px-3 text-[12px] font-medium"
                  style={{
                    backgroundColor: "var(--fp-surface-muted)",
                    color: "var(--fp-text)",
                  }}
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`} />
                  Refresh
                </button>
              </div>

              {/* System & Storage */}
              <div className="grid gap-4 text-[13px] sm:grid-cols-2">
                <div className="space-y-2">
                  <div className="font-medium" style={{ color: "var(--fp-text)" }}>
                    Hardware &amp; processing
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    OS: {system ? `${system.os.system} ${system.os.release} (${system.os.architecture})` : "—"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    CPU: {system?.hardware.cpu_model ?? "—"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Memory:{" "}
                    {system?.hardware.ram_total_gb != null
                      ? `${system.hardware.ram_available_gb ?? "—"} / ${system.hardware.ram_total_gb} GB free`
                      : "—"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    GPU: {system?.hardware.gpu_name ?? "—"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Processing mode: Local CPU
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Python: {system ? `${system.python_version}${system.python_executable_in_venv ? " (venv)" : ""}` : "—"}
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="font-medium" style={{ color: "var(--fp-text)" }}>
                    Database
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Status: {system?.database.connected ? "Connected" : "Unavailable"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Schema: {system?.database.schema_version ?? "—"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Size: {formatBytes(system?.database.file_size_bytes ?? null)}
                  </div>
                  <div className="break-all" style={{ color: "var(--fp-text-secondary)" }}>
                    Path: {system?.database.path ?? "—"}
                  </div>
                  <div style={{ color: "var(--fp-text-secondary)" }}>
                    Outside cloud sync:{" "}
                    {system?.database.outside_cloud_sync === undefined
                      ? "—"
                      : system.database.outside_cloud_sync
                        ? "Yes"
                        : "No"}
                  </div>
                </div>
              </div>

              {/* Models */}
              <div className="space-y-2">
                <div className="text-[13px] font-medium" style={{ color: "var(--fp-text)" }}>
                  Models ({models?.opencv_version ? `OpenCV ${models.opencv_version}` : "—"})
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[13px]">
                    <thead>
                      <tr style={{ color: "var(--fp-text-secondary)" }}>
                        <th className="py-1.5 pr-4 font-medium">Model</th>
                        <th className="py-1.5 pr-4 font-medium">Size</th>
                        <th className="py-1.5 pr-4 font-medium">License</th>
                        <th className="py-1.5 font-medium">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {models?.models.map((m) => (
                        <tr
                          key={m.key}
                          style={{ borderTop: "1px solid var(--fp-divider)" }}
                        >
                          <td className="py-2 pr-4" style={{ color: "var(--fp-text)" }}>
                            {m.display_name}
                          </td>
                          <td className="py-2 pr-4" style={{ color: "var(--fp-text-secondary)" }}>
                            {formatBytes(m.file_size_bytes)}
                          </td>
                          <td className="py-2 pr-4" style={{ color: "var(--fp-text-secondary)" }}>
                            {m.license}
                          </td>
                          <td
                            className="py-2"
                            style={{
                              color: m.ready ? "var(--fp-success)" : "var(--fp-error)",
                            }}
                          >
                            {m.ready ? "Ready" : m.opencv_load_status}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Dependencies */}
              <div className="space-y-2">
                <div className="text-[13px] font-medium" style={{ color: "var(--fp-text)" }}>
                  Installed packages
                </div>
                <div className="grid gap-1.5 text-[12px] sm:grid-cols-2 md:grid-cols-3">
                  {system?.dependencies.map((dep) => (
                    <div
                      key={dep.name}
                      className="flex justify-between gap-2 rounded-[8px] px-2.5 py-1.5"
                      style={{
                        backgroundColor: "var(--fp-bg)",
                        color: "var(--fp-text-secondary)",
                      }}
                    >
                      <span className="truncate" style={{ color: "var(--fp-text)" }}>
                        {dep.name}
                      </span>
                      <span className="shrink-0">
                        {dep.installed ? dep.version ?? "ok" : "missing"}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* About */}
      <section className="space-y-3 pb-4">
        <h2
          className="text-[18px] font-semibold tracking-[-0.015em]"
          style={{ color: "var(--fp-text)" }}
        >
          About
        </h2>
        <div
          className="flex items-center justify-between gap-4 rounded-[18px] p-5"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div className="flex items-center gap-3">
            <FaceprintLogo size={32} />
            <div>
              <div className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
                Faceprint
              </div>
              <div className="text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
                Version {system?.app_version ?? "1.0.0"} · Local facial recognition prototype
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
