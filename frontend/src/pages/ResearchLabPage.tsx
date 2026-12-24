import { useCallback, useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  Columns3,
  Copy,
  Database,
  Search,
  ShieldCheck,
} from "lucide-react";
import {
  cloneV1Database,
  getDatasetExplorer,
  getExperimentalStatus,
} from "@/services/api";
import { EdaTab } from "@/features/research/EdaTab";
import { ExperimentsTab } from "@/features/research/ExperimentsTab";
import { FeatureEngineeringTab } from "@/features/research/FeatureEngineeringTab";
import { FindingsTab } from "@/features/research/FindingsTab";
import { ModelLabTab } from "@/features/research/ModelLabTab";
import { PandasPlayground } from "@/features/research/PandasPlayground";
import { PreprocessingTab } from "@/features/research/PreprocessingTab";
import { VerificationTab } from "@/features/research/VerificationTab";
import { PlotlyChart } from "@/components/PlotlyChart";
import type {
  DatasetExplorerResponse,
  ExperimentalStatusResponse,
} from "@/types/research";

const WORKFLOW_STEPS = [
  { label: "Data Collection", active: false },
  { label: "Dataset Inspection", active: true },
  { label: "Preprocessing", active: false },
  { label: "Feature Engineering", active: false },
  { label: "Model Training", active: false },
  { label: "Evaluation", active: false },
  { label: "Research Conclusions", active: false },
] as const;

const DEFAULT_STATS_COLUMNS = [
  "quality_score",
  "brightness",
  "contrast",
  "sharpness",
  "yaw",
  "pitch",
];

function formatCell(value: string | number | null | undefined, type: "numerical" | "categorical"): string {
  if (value === null || value === undefined || value === "") return "—";
  if (type === "numerical" && typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toFixed(3).replace(/\.?0+$/, "");
  }
  return String(value);
}

export function ResearchLabPage() {
  const [activeTab, setActiveTab] = useState<"dataset" | "preprocessing" | "eda" | "features" | "model_lab" | "verification" | "experiments" | "findings">("dataset");
  const [showDataTable, setShowDataTable] = useState(false);
  const [expStatus, setExpStatus] = useState<ExperimentalStatusResponse | null>(null);
  const [cloneModalOpen, setCloneModalOpen] = useState(false);
  const [cloneConsent, setCloneConsent] = useState(false);
  const [cloning, setCloning] = useState(false);
  const [cloneMessage, setCloneMessage] = useState<string | null>(null);
  const [cloneError, setCloneError] = useState<string | null>(null);

  const [data, setData] = useState<DatasetExplorerResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [participant, setParticipant] = useState("all");
  const [session, setSession] = useState("all");
  const [pose, setPose] = useState("all");
  const [sortBy, setSortBy] = useState("sample_id");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [visibleCols, setVisibleCols] = useState<string[] | null>(null);
  const [colMenuOpen, setColMenuOpen] = useState(false);
  const [statsCols, setStatsCols] = useState<string[]>(DEFAULT_STATS_COLUMNS);

  const loadExperimentalStatus = useCallback(async () => {
    try {
      const status = await getExperimentalStatus();
      setExpStatus(status);
    } catch {
      // Non-fatal if status check fails briefly
    }
  }, []);

  const loadExplorer = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getDatasetExplorer({
        search: search.trim() || undefined,
        participant,
        session,
        pose,
        sortBy,
        sortDir,
        page,
        pageSize,
        statsColumns: statsCols,
      });
      setData(res);
      setVisibleCols((prev) =>
        prev ?? res.columns.filter((c) => c.default_visible).map((c) => c.key),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load dataset explorer.");
    } finally {
      setLoading(false);
    }
  }, [search, participant, session, pose, sortBy, sortDir, page, pageSize, statsCols]);

  useEffect(() => {
    void loadExperimentalStatus();
  }, [loadExperimentalStatus]);

  useEffect(() => {
    void loadExplorer();
  }, [loadExplorer]);

  const handleSort = (colKey: string) => {
    if (sortBy === colKey) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(colKey);
      setSortDir("asc");
    }
    setPage(1);
  };

  const toggleColumn = (key: string) => {
    setVisibleCols((prev) => {
      const current = prev ?? [];
      if (current.includes(key)) {
        if (current.length <= 1) return current;
        return current.filter((c) => c !== key);
      }
      return [...current, key];
    });
  };

  const toggleStatColumn = (key: string) => {
    setStatsCols((prev) =>
      prev.includes(key)
        ? prev.length <= 1
          ? prev
          : prev.filter((c) => c !== key)
        : [...prev, key],
    );
  };

  const clearFilters = () => {
    setSearch("");
    setParticipant("all");
    setSession("all");
    setPose("all");
    setSortBy("sample_id");
    setSortDir("asc");
    setPage(1);
  };

  const handleCloneFromV1 = async () => {
    if (!cloneConsent) return;
    setCloning(true);
    setCloneError(null);
    setCloneMessage(null);
    try {
      const res = await cloneV1Database(true);
      setCloneModalOpen(false);
      setCloneConsent(false);
      setCloneMessage(
        `Copied ${res.counts.participants} participants, ${res.counts.sessions} sessions, and ${res.counts.embeddings} samples into the isolated experimental database.`,
      );
      await loadExperimentalStatus();
      await loadExplorer();
    } catch (err) {
      setCloneError(err instanceof Error ? err.message : "Failed to clone V1 dataset.");
    } finally {
      setCloning(false);
    }
  };

  const overview = data?.overview;
  const activeColumns =
    data?.columns.filter((c) => (visibleCols ? visibleCols.includes(c.key) : c.default_visible)) ??
    [];
  const hasFilters = Boolean(search.trim()) || participant !== "all" || session !== "all" || pose !== "all";

  return (
    <div className="mx-auto w-full max-w-[1280px] flex-1 space-y-7 px-5 py-8 sm:px-8 lg:py-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1
            className="text-[30px] font-semibold tracking-[-0.025em] sm:text-[34px]"
            style={{ color: "var(--fp-text)" }}
          >
            Research Lab
          </h1>
          <p className="mt-1.5 text-[15px]" style={{ color: "var(--fp-text-secondary)" }}>
            Inspect your experimental biometric metadata table, quality indicators, and descriptive statistics.
          </p>
        </div>

        {expStatus?.can_clone_from_v1 && (
          <button
            type="button"
            onClick={() => {
              setCloneError(null);
              setCloneModalOpen(true);
            }}
            className="inline-flex h-10 items-center gap-2 rounded-[12px] px-4 text-[13px] font-medium transition-colors"
            style={{
              backgroundColor: "var(--fp-surface)",
              color: "var(--fp-text)",
              border: "1px solid var(--fp-divider)",
              boxShadow: "var(--fp-shadow-sm)",
            }}
          >
            <Copy className="h-3.5 w-3.5" style={{ color: "var(--fp-accent)" }} />
            Copy stable V1 dataset
          </button>
        )}
      </div>

      {/* Research workflow strip */}
      <nav
        aria-label="Research workflow"
        className="flex flex-wrap items-center gap-x-2 gap-y-2 rounded-[14px] px-4 py-2.5 text-[12px]"
        style={{
          backgroundColor: "var(--fp-surface)",
          border: "1px solid var(--fp-divider)",
        }}
      >
        {WORKFLOW_STEPS.map((step, idx) => (
          <div key={step.label} className="flex items-center gap-2">
            <span
              className="rounded-[7px] px-2 py-0.5 font-medium"
              style={{
                backgroundColor: step.active ? "var(--fp-selected-bg)" : "transparent",
                color: step.active ? "var(--fp-accent)" : "var(--fp-text-secondary)",
              }}
            >
              {step.label}
            </span>
            {idx < WORKFLOW_STEPS.length - 1 && (
              <span style={{ color: "var(--fp-divider)" }}>→</span>
            )}
          </div>
        ))}
      </nav>

      {/* Isolated Experimental DB notice */}
      {expStatus && (
        <div
          className="flex flex-wrap items-center justify-between gap-3 rounded-[14px] px-4 py-3 text-[13px]"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div className="flex items-center gap-2.5">
            <Database className="h-4 w-4 shrink-0" style={{ color: "var(--fp-accent)" }} />
            <span style={{ color: "var(--fp-text)" }}>
              {expStatus.isolated_from_v1
                ? "Isolated experimental database"
                : "Database active"}
              {expStatus.outside_cloud_sync ? " · Outside cloud sync" : ""}
            </span>
            <span style={{ color: "var(--fp-text-secondary)" }}>
              ({expStatus.experimental.participants} participants, {expStatus.experimental.sessions} sessions, {expStatus.experimental.embeddings} samples)
            </span>
          </div>
          {expStatus.stable_v1.exists && (
            <span className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Stable V1 preserved untouched ({expStatus.stable_v1.embeddings} samples)
            </span>
          )}
        </div>
      )}

      {cloneMessage && (
        <p className="text-[13px]" style={{ color: "var(--fp-success)" }}>
          {cloneMessage}
        </p>
      )}

      {/* Opt-in consent confirmation modal for copying V1 dataset */}
      {cloneModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 px-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="clone-v1-title"
        >
          <div
            className="w-full max-w-[440px] rounded-[20px] p-6"
            style={{
              backgroundColor: "var(--fp-surface)",
              border: "1px solid var(--fp-divider)",
              boxShadow: "var(--fp-shadow-md)",
            }}
          >
            <h2 id="clone-v1-title" className="text-[18px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Copy stable V1 dataset
            </h2>
            <p className="mt-2 text-[14px] leading-relaxed" style={{ color: "var(--fp-text-secondary)" }}>
              Creates a separate point-in-time copy in your isolated experimental database using
              SQLite&apos;s backup API. The original V1 database is opened read-only and never modified.
            </p>
            {expStatus && (
              <div
                className="mt-3 rounded-[10px] px-3 py-2 text-[12px]"
                style={{ backgroundColor: "var(--fp-bg)", color: "var(--fp-text-secondary)" }}
              >
                Source: {expStatus.stable_v1.participants} participants · {expStatus.stable_v1.sessions} sessions · {expStatus.stable_v1.embeddings} samples
              </div>
            )}
            <label className="mt-4 flex cursor-pointer items-start gap-2.5 text-[13px]">
              <input
                type="checkbox"
                checked={cloneConsent}
                onChange={(e) => setCloneConsent(e.target.checked)}
                className="mt-0.5 h-4 w-4 accent-[#2859D9]"
              />
              <span style={{ color: "var(--fp-text)" }}>
                I authorize copying this local consented dataset into the isolated experimental database.
              </span>
            </label>
            {cloneError && (
              <p className="mt-2 text-[13px]" style={{ color: "var(--fp-error)" }}>
                {cloneError}
              </p>
            )}
            <div className="mt-5 flex justify-end gap-2.5">
              <button
                type="button"
                onClick={() => {
                  setCloneModalOpen(false);
                  setCloneConsent(false);
                }}
                className="h-10 rounded-[10px] px-4 text-[13px] font-medium"
                style={{
                  backgroundColor: "var(--fp-bg)",
                  color: "var(--fp-text-secondary)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={!cloneConsent || cloning}
                onClick={() => void handleCloneFromV1()}
                className="h-10 rounded-[10px] px-4 text-[13px] font-medium disabled:opacity-45"
                style={{
                  backgroundColor: "var(--fp-accent)",
                  color: "var(--fp-accent-text)",
                }}
              >
                {cloning ? "Copying..." : "Copy dataset"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Research Lab Tabs */}
      <div
        className="flex flex-wrap gap-1 rounded-[12px] p-1"
        style={{ backgroundColor: "var(--fp-surface-muted)", border: "1px solid var(--fp-divider)" }}
        role="tablist"
        aria-label="Research Lab sections"
      >
        {(
          [
            { id: "dataset", label: "Dataset" },
            { id: "preprocessing", label: "Preprocessing" },
            { id: "eda", label: "EDA" },
            { id: "features", label: "Feature Engineering" },
            { id: "model_lab", label: "Model Lab" },
            { id: "verification", label: "Verification" },
            { id: "experiments", label: "Experiments" },
            { id: "findings", label: "Findings" },
          ] as const
        ).map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className="rounded-[9px] px-4 py-1.5 text-[13px] font-medium transition-colors"
              style={{
                backgroundColor: active ? "var(--fp-surface)" : "transparent",
                color: active ? "var(--fp-text)" : "var(--fp-text-secondary)",
                boxShadow: active ? "var(--fp-shadow-sm)" : "none",
              }}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === "preprocessing" && <PreprocessingTab />}
      {activeTab === "eda" && <EdaTab />}
      {activeTab === "features" && <FeatureEngineeringTab />}
      {activeTab === "model_lab" && <ModelLabTab />}
      {activeTab === "verification" && <VerificationTab />}
      {activeTab === "experiments" && <ExperimentsTab />}
      {activeTab === "findings" && <FindingsTab />}

      {activeTab === "dataset" && (
        <>
          {error && (
            <p className="text-[14px]" style={{ color: "var(--fp-error)" }}>
              {error}
            </p>
          )}

      {/* Dataset Overview Summary */}
      {overview && (
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              label: "Participants & sessions",
              value: `${overview.participant_count} · ${overview.session_count}`,
              hint: "Consented profiles · capture sessions",
            },
            {
              label: "Valid samples & shape",
              value: `${overview.valid_sample_count} (${overview.dataset_shape[0]}×${overview.dataset_shape[1]})`,
              hint: `${overview.feature_count} metadata features`,
            },
            {
              label: "Feature types",
              value: `${overview.numerical_count} num · ${overview.categorical_count} cat`,
              hint: "Embeddings kept private on backend",
            },
            {
              label: "Data integrity",
              value: `${overview.missing_total} missing · ${overview.duplicate_exact_count} dup`,
              hint: `${overview.invalid_values} invalid · ${overview.duplicate_near_count} near-dup`,
            },
          ].map((stat) => (
            <div
              key={stat.label}
              className="rounded-[16px] p-4"
              style={{
                backgroundColor: "var(--fp-surface)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                {stat.label}
              </div>
              <div
                className="mt-1 text-[20px] font-semibold tabular-nums tracking-[-0.02em]"
                style={{ color: "var(--fp-text)" }}
              >
                {stat.value}
              </div>
              <div className="mt-1 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                {stat.hint}
              </div>
            </div>
          ))}
        </section>
      )}

      {/* Empty Dataset State */}
      {!loading && data?.status === "empty" && (
        <section
          className="rounded-[20px] px-6 py-12 text-center"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <h2 className="text-[18px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Experimental dataset is empty
          </h2>
          <p
            className="mx-auto mt-2 max-w-md text-[14px]"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            Enroll a face inside the experimental workspace or copy your consented stable V1
            dataset above to explore real metadata and statistics.
          </p>
        </section>
      )}

      {/* Visual Class & Pose Distributions (Primary) */}
      {overview && overview.class_distribution.length > 0 && (
        <section className="grid gap-5 lg:grid-cols-2">
          <div
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Samples &amp; sessions per participant
            </h2>
            <PlotlyChart
              height={240}
              showToolbar
              exportName="dataset-participants"
              data={[
                {
                  type: "bar",
                  name: "Samples",
                  x: overview.class_distribution.map((c) => c.participant_code),
                  y: overview.class_distribution.map((c) => c.sample_count),
                  marker: { color: "#2859D9" },
                },
                {
                  type: "bar",
                  name: "Sessions",
                  x: overview.class_distribution.map((c) => c.participant_code),
                  y: overview.class_distribution.map((c) => c.session_count),
                  marker: { color: "#18765B" },
                },
              ]}
              layout={{ barmode: "group", yaxis: { title: "Count" } }}
            />
          </div>

          <div
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Head pose distribution
            </h2>
            <PlotlyChart
              height={240}
              showToolbar
              exportName="dataset-poses"
              data={[
                {
                  type: "bar",
                  x: ((overview as unknown as { pose_distribution?: Array<{ pose_category: string; sample_count: number }> }).pose_distribution ?? []).map((p) => p.pose_category),
                  y: ((overview as unknown as { pose_distribution?: Array<{ pose_category: string; sample_count: number }> }).pose_distribution ?? []).map((p) => p.sample_count),
                  marker: { color: "#5357B7" },
                },
              ]}
              layout={{ yaxis: { title: "Samples" } }}
            />
          </div>
        </section>
      )}

      {/* Toggle for Detailed Data Table & Pandas Playground */}
      {data && data.status === "ok" && (
        <div className="flex justify-end">
          <button
            type="button"
            onClick={() => setShowDataTable((v) => !v)}
            className="h-9 rounded-[10px] px-4 text-[13px] font-medium"
            style={{
              backgroundColor: showDataTable ? "var(--fp-selected-bg)" : "var(--fp-surface)",
              color: showDataTable ? "var(--fp-accent)" : "var(--fp-text)",
              border: "1px solid var(--fp-divider)",
            }}
          >
            {showDataTable ? "Hide data table" : "View data table"}
          </button>
        </div>
      )}

      {/* Spreadsheet-like Dataset Table */}
      {showDataTable && data && data.status === "ok" && (
        <section
          className="rounded-[18px]"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          {/* Toolbar */}
          <div
            className="flex flex-wrap items-center gap-3 p-4"
            style={{ borderBottom: "1px solid var(--fp-divider)" }}
          >
            <div className="relative min-w-[200px] flex-1">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2"
                style={{ color: "var(--fp-text-secondary)" }}
              />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                placeholder="Search sample, participant, session, pose..."
                className="h-9 w-full rounded-[10px] pl-9 pr-3 text-[13px] outline-none"
                style={{
                  backgroundColor: "var(--fp-bg)",
                  color: "var(--fp-text)",
                  border: "1px solid var(--fp-divider)",
                }}
              />
            </div>

            <select
              value={participant}
              onChange={(e) => {
                setParticipant(e.target.value);
                setPage(1);
              }}
              aria-label="Filter by participant"
              className="h-9 rounded-[10px] px-2.5 text-[13px] outline-none"
              style={{
                backgroundColor: "var(--fp-bg)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <option value="all">All participants</option>
              {data.available_filters.participants.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>

            <select
              value={session}
              onChange={(e) => {
                setSession(e.target.value);
                setPage(1);
              }}
              aria-label="Filter by session"
              className="h-9 rounded-[10px] px-2.5 text-[13px] outline-none"
              style={{
                backgroundColor: "var(--fp-bg)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <option value="all">All sessions</option>
              {data.available_filters.sessions.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>

            <select
              value={pose}
              onChange={(e) => {
                setPose(e.target.value);
                setPage(1);
              }}
              aria-label="Filter by head pose"
              className="h-9 rounded-[10px] px-2.5 text-[13px] outline-none"
              style={{
                backgroundColor: "var(--fp-bg)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
              }}
            >
              <option value="all">All poses</option>
              {data.available_filters.poses.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>

            <div className="relative">
              <button
                type="button"
                onClick={() => setColMenuOpen((v) => !v)}
                className="inline-flex h-9 items-center gap-1.5 rounded-[10px] px-3 text-[13px] font-medium"
                style={{
                  backgroundColor: "var(--fp-bg)",
                  color: "var(--fp-text)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                <Columns3 className="h-3.5 w-3.5" />
                Columns
              </button>
              {colMenuOpen && (
                <div
                  className="absolute right-0 top-11 z-30 w-52 rounded-[12px] p-2"
                  style={{
                    backgroundColor: "var(--fp-surface)",
                    border: "1px solid var(--fp-divider)",
                    boxShadow: "var(--fp-shadow-md)",
                  }}
                >
                  {data.columns.map((col) => {
                    const checked = visibleCols ? visibleCols.includes(col.key) : col.default_visible;
                    return (
                      <label
                        key={col.key}
                        className="flex cursor-pointer items-center gap-2 rounded-[7px] px-2 py-1.5 text-[12px]"
                        style={{ color: "var(--fp-text)" }}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleColumn(col.key)}
                          className="accent-[#2859D9]"
                        />
                        <span>{col.label}</span>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>

            {hasFilters && (
              <button
                type="button"
                onClick={clearFilters}
                className="text-[12px] font-medium"
                style={{ color: "var(--fp-accent)" }}
              >
                Clear
              </button>
            )}
          </div>

          {/* Scrollable Table */}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[13px]">
              <thead>
                <tr
                  style={{
                    backgroundColor: "var(--fp-bg)",
                    borderBottom: "1px solid var(--fp-divider)",
                    color: "var(--fp-text-secondary)",
                  }}
                >
                  {activeColumns.map((col) => {
                    const isSorted = sortBy === col.key;
                    return (
                      <th key={col.key} className="whitespace-nowrap px-3.5 py-2.5 font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort(col.key)}
                          className="inline-flex items-center gap-1 hover:opacity-80"
                        >
                          <span>{col.label}</span>
                          {isSorted ? (
                            sortDir === "asc" ? (
                              <ArrowUp className="h-3 w-3" style={{ color: "var(--fp-accent)" }} />
                            ) : (
                              <ArrowDown className="h-3 w-3" style={{ color: "var(--fp-accent)" }} />
                            )
                          ) : (
                            <ArrowUpDown className="h-3 w-3 opacity-40" />
                          )}
                        </button>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {data.rows.length === 0 ? (
                  <tr>
                    <td
                      colSpan={activeColumns.length}
                      className="px-4 py-8 text-center text-[13px]"
                      style={{ color: "var(--fp-text-secondary)" }}
                    >
                      No samples match the active filters.
                    </td>
                  </tr>
                ) : (
                  data.rows.map((row, rIdx) => (
                    <tr
                      key={`${row.sample_id ?? rIdx}`}
                      style={{ borderBottom: "1px solid var(--fp-divider)" }}
                    >
                      {activeColumns.map((col) => (
                        <td
                          key={col.key}
                          className={`whitespace-nowrap px-3.5 py-2 ${col.type === "numerical" ? "tabular-nums" : ""}`}
                          style={{
                            color:
                              col.key === "sample_id"
                                ? "var(--fp-text)"
                                : "var(--fp-text-secondary)",
                          }}
                        >
                          {formatCell(row[col.key], col.type)}
                        </td>
                      ))}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-[12px]">
            <span style={{ color: "var(--fp-text-secondary)" }}>
              Showing {data.rows.length} of {data.pagination.total_filtered} filtered samples
            </span>
            <div className="flex items-center gap-3">
              <select
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value));
                  setPage(1);
                }}
                aria-label="Rows per page"
                className="h-8 rounded-[8px] px-2 text-[12px] outline-none"
                style={{
                  backgroundColor: "var(--fp-bg)",
                  color: "var(--fp-text)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                {[15, 25, 50, 100].map((n) => (
                  <option key={n} value={n}>
                    {n} / page
                  </option>
                ))}
              </select>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={data.pagination.page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  aria-label="Previous page"
                  className="flex h-8 w-8 items-center justify-center rounded-[8px] disabled:opacity-35"
                  style={{
                    backgroundColor: "var(--fp-bg)",
                    border: "1px solid var(--fp-divider)",
                  }}
                >
                  <ChevronLeft className="h-4 w-4" />
                </button>
                <span className="px-1.5 tabular-nums" style={{ color: "var(--fp-text)" }}>
                  {data.pagination.page} / {Math.max(1, data.pagination.total_pages)}
                </span>
                <button
                  type="button"
                  disabled={data.pagination.page >= data.pagination.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  aria-label="Next page"
                  className="flex h-8 w-8 items-center justify-center rounded-[8px] disabled:opacity-35"
                  style={{
                    backgroundColor: "var(--fp-bg)",
                    border: "1px solid var(--fp-divider)",
                  }}
                >
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Descriptive Statistics Panel (Pandas/NumPy on filtered subset) */}
      {showDataTable && data && data.status === "ok" && (
        <section
          className="rounded-[18px] p-5"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
                Descriptive statistics
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                Computed with Pandas and NumPy on the active filtered subset ({data.pagination.total_filtered} samples).
              </p>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5">
            {data.overview.numerical_features.map((feat) => {
              const active = statsCols.includes(feat);
              return (
                <button
                  key={feat}
                  type="button"
                  onClick={() => toggleStatColumn(feat)}
                  className="rounded-[8px] px-2.5 py-1 text-[12px] font-medium transition-colors"
                  style={{
                    backgroundColor: active ? "var(--fp-selected-bg)" : "var(--fp-bg)",
                    color: active ? "var(--fp-accent)" : "var(--fp-text-secondary)",
                    border: "1px solid var(--fp-divider)",
                  }}
                >
                  {feat.replace(/_/g, " ")}
                </button>
              );
            })}
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-[13px]">
              <thead>
                <tr
                  style={{
                    color: "var(--fp-text-secondary)",
                    borderBottom: "1px solid var(--fp-divider)",
                  }}
                >
                  <th className="py-2 pr-4 font-medium">Feature</th>
                  <th className="py-2 pr-4 font-medium">Count</th>
                  <th className="py-2 pr-4 font-medium">Missing</th>
                  <th className="py-2 pr-4 font-medium">Mean</th>
                  <th className="py-2 pr-4 font-medium">Std</th>
                  <th className="py-2 pr-4 font-medium">Min</th>
                  <th className="py-2 pr-4 font-medium">Q25</th>
                  <th className="py-2 pr-4 font-medium">Median</th>
                  <th className="py-2 pr-4 font-medium">Q75</th>
                  <th className="py-2 pr-4 font-medium">Max</th>
                  <th className="py-2 font-medium">IQR</th>
                </tr>
              </thead>
              <tbody>
                {data.descriptive_stats.map((st) => (
                  <tr
                    key={st.feature}
                    style={{ borderBottom: "1px solid var(--fp-divider)" }}
                  >
                    <td className="py-2 pr-4 font-medium">{st.feature.replace(/_/g, " ")}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.count}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.missing}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.mean ?? "—"}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.std ?? "—"}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.min ?? "—"}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.q25 ?? "—"}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.median ?? "—"}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.q75 ?? "—"}</td>
                    <td className="py-2 pr-4 tabular-nums">{st.max ?? "—"}</td>
                    <td className="py-2 tabular-nums">{st.iqr ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Pandas Manipulation Playground */}
      {showDataTable && data && data.status === "ok" && <PandasPlayground />}
        </>
      )}

      {/* Privacy notice */}
      <div className="flex items-center gap-2 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
        <ShieldCheck className="h-4 w-4 shrink-0" style={{ color: "var(--fp-success)" }} />
        <span>{data?.privacy_notice ?? "Raw 128-dimensional biometric embeddings remain private on the backend."}</span>
      </div>
    </div>
  );
}
