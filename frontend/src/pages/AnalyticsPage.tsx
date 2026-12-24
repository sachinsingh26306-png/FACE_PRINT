import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { RefreshCw } from "lucide-react";
import { PlotlyChart } from "@/components/PlotlyChart";
import { useTheme } from "@/context/ThemeContext";
import { getAnalyticsEndpoint, runFullAnalytics } from "@/services/api";

type TabId = "overview" | "quality" | "clustering" | "models" | "verification";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "quality", label: "Data quality" },
  { id: "clustering", label: "Clustering" },
  { id: "models", label: "Model performance" },
  { id: "verification", label: "Verification" },
];

/* Lightweight response interfaces for Insights tabs */
interface SummaryData {
  total_participants: number;
  total_sessions: number;
  total_valid_samples: number;
  excluded_samples: number;
  samples_per_participant: Record<string, number>;
  samples_per_pose: Record<string, number>;
  requirements: string[];
}

interface QualityData {
  total_raw_samples: number;
  valid_samples: number;
  excluded_samples: number;
  excluded_reasons: Record<string, number>;
  duplicate_exact_count: number;
  duplicate_near_count: number;
  quality_histogram: { bins: string[]; counts: number[] };
}

interface EdaData {
  observations: string[];
}

interface CorrelationData {
  method: string;
  features: string[];
  matrix: number[][];
  caveat: string;
}

interface PcaData {
  status: string;
  explained_variance_ratio: number[];
  cumulative_variance: number[];
  components_for_90_pct: number | null;
  components_for_95_pct: number | null;
  note?: string;
}

interface ClusterMetricRow {
  k?: number;
  eps?: number;
  inertia?: number;
  n_clusters: number;
  noise_count: number;
  silhouette: number | null;
  davies_bouldin: number | null;
  ari: number | null;
  nmi: number | null;
}

interface ClusteringData {
  status: string;
  message?: string;
  kmeans: { sweep: ClusterMetricRow[]; best: ClusterMetricRow | null };
  dbscan: { sweep: ClusterMetricRow[]; best: ClusterMetricRow | null };
  agglomerative: { sweep: ClusterMetricRow[]; best: ClusterMetricRow | null };
  note?: string;
}

interface ModelRow {
  name: string;
  train_accuracy: number;
  val_accuracy: number | null;
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  overfitting_gap: number;
  train_duration_ms: number;
  confusion_matrix: number[][];
}

interface ExcludedParticipant {
  participant_code: string;
  session_count: number;
  reason: string;
}

interface ClassificationData {
  status: string;
  message?: string;
  evaluation_mode?: string;
  evaluation_mode_label?: string;
  split_strategy?: string;
  included_participants?: string[];
  excluded_participants?: ExcludedParticipant[];
  labels?: string[];
  train_samples?: number;
  val_samples?: number;
  test_samples?: number;
  models: ModelRow[];
  limitations?: string;
}

interface VerificationData {
  status: string;
  message?: string;
  evaluation_mode?: string;
  evaluation_mode_label?: string;
  included_participants?: string[];
  excluded_participants?: ExcludedParticipant[];
  genuine_pair_count?: number;
  impostor_pair_count?: number;
  roc_auc?: number;
  eer?: number;
  candidate_eer_threshold?: number;
  current_live_threshold?: number;
  independent_test?: {
    calibration_sessions: string;
    test_sessions: string;
    calibration_threshold: number;
    calibration_eer: number;
    calibration_roc_auc: number;
    test_genuine_pairs: number;
    test_impostor_pairs: number;
    test_far: number;
    test_frr: number;
    test_tar: number;
  } | null;
  genuine_stats?: { histogram: { centers: number[]; counts: number[] } };
  impostor_stats?: { histogram: { centers: number[]; counts: number[] } };
  roc_curve?: { fpr: number; tpr: number }[];
  threshold_tradeoff?: { threshold: number; far: number; frr: number }[];
  note?: string;
}

interface RecommendationsData {
  status: string;
  participants: { participant_code: string; display_name: string }[];
  similarity_matrix: number[][];
  note?: string;
}

function Surface({
  title,
  subtitle,
  children,
}: {
  title?: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  return (
    <section
      className="rounded-[18px] p-5 sm:p-6"
      style={{
        backgroundColor: "var(--fp-surface)",
        border: "1px solid var(--fp-divider)",
      }}
    >
      {title && (
        <div className="mb-4">
          <h2 className="text-[16px] font-semibold" style={{ color: "var(--fp-text)" }}>
            {title}
          </h2>
          {subtitle && (
            <p className="mt-1 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
              {subtitle}
            </p>
          )}
        </div>
      )}
      {children}
    </section>
  );
}

function EmptyRequirement({
  message,
  actionLabel = "Add another session",
  to = "/scanner",
}: {
  message: string;
  actionLabel?: string;
  to?: string;
}) {
  return (
    <div
      className="rounded-[18px] px-6 py-12 text-center"
      style={{
        backgroundColor: "var(--fp-surface)",
        border: "1px solid var(--fp-divider)",
      }}
    >
      <p
        className="mx-auto max-w-[460px] text-[15px] leading-relaxed"
        style={{ color: "var(--fp-text-secondary)" }}
      >
        {message}
      </p>
      <Link
        to={to}
        className="mt-6 inline-flex h-11 items-center rounded-[12px] px-5 text-[14px] font-medium transition-opacity hover:opacity-90"
        style={{
          backgroundColor: "var(--fp-accent)",
          color: "var(--fp-accent-text)",
        }}
      >
        {actionLabel}
      </Link>
    </div>
  );
}

export function AnalyticsPage() {
  const { resolved } = useTheme();
  const isDark = resolved === "dark";
  const accent = isDark ? "#8FAEFF" : "#2859D9";
  const secondary = isDark ? "#6B7280" : "#9CA3AF";
  const success = isDark ? "#4CC39B" : "#18765B";
  const errorColor = isDark ? "#F07373" : "#C73636";

  const [tab, setTab] = useState<TabId>("overview");
  const [corrMethod, setCorrMethod] = useState<"pearson" | "spearman">("pearson");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [summary, setSummary] = useState<SummaryData | null>(null);
  const [pca, setPca] = useState<PcaData | null>(null);
  const [recs, setRecs] = useState<RecommendationsData | null>(null);
  const [quality, setQuality] = useState<QualityData | null>(null);
  const [eda, setEda] = useState<EdaData | null>(null);
  const [corr, setCorr] = useState<CorrelationData | null>(null);
  const [clustering, setClustering] = useState<ClusteringData | null>(null);
  const [classification, setClassification] = useState<ClassificationData | null>(null);
  const [verification, setVerification] = useState<VerificationData | null>(null);

  const loadTabData = useCallback(
    async (target: TabId, method = corrMethod) => {
      setError(null);
      try {
        if (target === "overview") {
          const [s, p, r] = await Promise.all([
            getAnalyticsEndpoint<SummaryData>("summary"),
            getAnalyticsEndpoint<PcaData>("pca"),
            getAnalyticsEndpoint<RecommendationsData>("recommendations"),
          ]);
          setSummary(s);
          setPca(p);
          setRecs(r);
        } else if (target === "quality") {
          const [q, e, c] = await Promise.all([
            getAnalyticsEndpoint<QualityData>("quality"),
            getAnalyticsEndpoint<EdaData>("eda"),
            getAnalyticsEndpoint<CorrelationData>(`correlations?method=${method}`),
          ]);
          setQuality(q);
          setEda(e);
          setCorr(c);
        } else if (target === "clustering") {
          setClustering(await getAnalyticsEndpoint<ClusteringData>("clustering"));
        } else if (target === "models") {
          setClassification(await getAnalyticsEndpoint<ClassificationData>("classification"));
        } else if (target === "verification") {
          setVerification(await getAnalyticsEndpoint<VerificationData>("verification"));
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not load insights.");
      }
    },
    [corrMethod],
  );

  useEffect(() => {
    void loadTabData(tab);
  }, [tab, loadTabData]);

  const handleRunAll = async () => {
    setRunning(true);
    setError(null);
    try {
      await runFullAnalytics();
      await loadTabData(tab);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="mx-auto w-full max-w-[1160px] space-y-6 px-5 py-10 sm:px-8">
      {/* Clean heading + explicit Run analysis button */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1
            className="text-[32px] font-semibold tracking-[-0.025em]"
            style={{ color: "var(--fp-text)" }}
          >
            Insights
          </h1>
          <p className="mt-1 text-[15px]" style={{ color: "var(--fp-text-secondary)" }}>
            Understand how your saved facial data behaves and compares.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void handleRunAll()}
          disabled={running}
          className="inline-flex h-10 items-center gap-2 rounded-[12px] px-4 text-[13px] font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
          style={{
            backgroundColor: "var(--fp-surface)",
            color: "var(--fp-text)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <RefreshCw className={`h-3.5 w-3.5 ${running ? "animate-spin" : ""}`} />
          {running ? "Running..." : "Run analysis"}
        </button>
      </div>

      {/* Unboxed clean tab strip */}
      <div
        role="tablist"
        aria-label="Insights sections"
        className="flex gap-6 overflow-x-auto"
        style={{ borderBottom: "1px solid var(--fp-divider)" }}
      >
        {TABS.map(({ id, label }) => {
          const active = tab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setTab(id)}
              className="relative shrink-0 rounded-t-[6px] px-0.5 pb-3 pt-1 text-[14px] font-medium transition-colors"
              style={{
                color: active ? "var(--fp-text)" : "var(--fp-text-secondary)",
              }}
            >
              {label}
              {active && (
                <span
                  className="absolute bottom-0 left-0 right-0 h-[2px] rounded-full"
                  style={{ backgroundColor: "var(--fp-accent)" }}
                />
              )}
            </button>
          );
        })}
      </div>

      {error && (
        <p className="text-[14px]" style={{ color: "var(--fp-error)" }}>
          {error}
        </p>
      )}

      {/* TAB 1: Overview */}
      {tab === "overview" && summary && (
        <div className="space-y-6">
          {summary.total_valid_samples === 0 ? (
            <EmptyRequirement
              message="Add your first face profile to generate real insights from your local dataset."
              actionLabel="Add your face"
            />
          ) : (
            <>
              <p className="text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
                {summary.total_participants} participants · {summary.total_sessions} sessions ·{" "}
                {summary.total_valid_samples} valid samples
              </p>

              <div className="grid gap-6 lg:grid-cols-2">
                <Surface title="Samples per participant">
                  <PlotlyChart
                    data={[
                      {
                        type: "bar",
                        x: Object.keys(summary.samples_per_participant),
                        y: Object.values(summary.samples_per_participant),
                        marker: { color: accent },
                      },
                    ]}
                    layout={{
                      xaxis: { title: "Participant code" },
                      yaxis: { title: "Accepted samples" },
                    }}
                    height={250}
                  />
                </Surface>

                <Surface title="Samples by head pose">
                  <PlotlyChart
                    data={[
                      {
                        type: "bar",
                        x: Object.keys(summary.samples_per_pose),
                        y: Object.values(summary.samples_per_pose),
                        marker: { color: accent },
                      },
                    ]}
                    layout={{
                      xaxis: { title: "Head pose category" },
                      yaxis: { title: "Accepted samples" },
                    }}
                    height={250}
                  />
                </Surface>
              </div>

              {pca && pca.status === "ok" && (
                <Surface
                  title="Explained variance across components"
                  subtitle={`${pca.components_for_90_pct} components preserve 90% of observed variance; ${pca.components_for_95_pct} preserve 95%.`}
                >
                  <PlotlyChart
                    data={[
                      {
                        type: "bar",
                        name: "Individual",
                        x: pca.explained_variance_ratio.map((_, i) => `PC${i + 1}`),
                        y: pca.explained_variance_ratio.map((v) => +(v * 100).toFixed(2)),
                        marker: { color: accent, opacity: 0.55 },
                      },
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        name: "Cumulative",
                        x: pca.cumulative_variance.map((_, i) => `PC${i + 1}`),
                        y: pca.cumulative_variance.map((v) => +(v * 100).toFixed(2)),
                        line: { color: accent, width: 2 },
                        marker: { size: 5, color: accent },
                      },
                    ]}
                    layout={{
                      yaxis: { title: "Variance (%)", range: [0, 105] },
                      legend: { orientation: "h", y: 1.15 },
                    }}
                    height={280}
                  />
                </Surface>
              )}

              {recs && recs.status === "ok" && (
                <Surface
                  title="Profile similarity matrix"
                  subtitle="Cosine similarity between normalized participant representations (excludes traits or probability claims)."
                >
                  <PlotlyChart
                    data={[
                      {
                        type: "heatmap",
                        x: recs.participants.map((p) => p.participant_code),
                        y: recs.participants.map((p) => p.participant_code),
                        z: recs.similarity_matrix,
                        zmin: -0.2,
                        zmax: 1.0,
                        colorscale: isDark
                          ? [
                              [0, "#1A1C20"],
                              [1, "#8FAEFF"],
                            ]
                          : [
                              [0, "#F0F2F5"],
                              [1, "#2859D9"],
                            ],
                      },
                    ]}
                    layout={{ margin: { t: 16, b: 40, l: 56, r: 24 } }}
                    height={260}
                  />
                </Surface>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 2: Data quality */}
      {tab === "quality" && quality && (
        <div className="space-y-6">
          {quality.valid_samples === 0 ? (
            <EmptyRequirement
              message="No samples are available yet to evaluate data quality."
              actionLabel="Add your face"
            />
          ) : (
            <>
              <div className="grid gap-6 lg:grid-cols-2">
                <Surface
                  title="Quality score distribution"
                  subtitle={`${quality.valid_samples} valid · ${quality.excluded_samples} excluded · ${quality.duplicate_exact_count} exact duplicates`}
                >
                  <PlotlyChart
                    data={[
                      {
                        type: "bar",
                        x: quality.quality_histogram.bins,
                        y: quality.quality_histogram.counts,
                        marker: { color: accent },
                      },
                    ]}
                    layout={{
                      xaxis: { title: "Quality score bin (0–1)" },
                      yaxis: { title: "Samples" },
                    }}
                    height={260}
                  />
                </Surface>

                <Surface title="Observations">
                  <ul className="space-y-3 text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
                    {eda?.observations.map((obs) => (
                      <li key={obs} className="leading-relaxed">
                        {obs}
                      </li>
                    ))}
                  </ul>
                </Surface>
              </div>

              {corr && corr.features.length >= 2 && (
                <Surface
                  title="Feature correlation heatmap"
                  subtitle={corr.caveat}
                >
                  <div className="mb-3 flex gap-2">
                    {(["pearson", "spearman"] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => {
                          setCorrMethod(m);
                          void loadTabData("quality", m);
                        }}
                        className="rounded-[9px] px-3 py-1.5 text-[12px] font-medium capitalize"
                        style={{
                          backgroundColor:
                            corrMethod === m ? "var(--fp-selected-bg)" : "var(--fp-surface-muted)",
                          color: corrMethod === m ? "var(--fp-accent)" : "var(--fp-text-secondary)",
                        }}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                  <PlotlyChart
                    data={[
                      {
                        type: "heatmap",
                        x: corr.features,
                        y: corr.features,
                        z: corr.matrix,
                        zmin: -1,
                        zmax: 1,
                        colorscale: "RdBu",
                      },
                    ]}
                    layout={{ margin: { t: 16, b: 96, l: 108, r: 24 } }}
                    height={360}
                  />
                </Surface>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 3: Clustering */}
      {tab === "clustering" && clustering && (
        <div className="space-y-6">
          {clustering.status !== "ok" ? (
            <EmptyRequirement
              message={clustering.message ?? "Add more samples to explore clustering."}
              actionLabel="Add your face"
            />
          ) : (
            <>
              <div className="grid gap-6 lg:grid-cols-2">
                <Surface title="K-Means elbow curve" subtitle="Lower inertia means tighter groupings.">
                  <PlotlyChart
                    data={[
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        x: clustering.kmeans.sweep.map((r) => r.k),
                        y: clustering.kmeans.sweep.map((r) => r.inertia),
                        line: { color: accent, width: 2 },
                        marker: { size: 6, color: accent },
                      },
                    ]}
                    layout={{ xaxis: { title: "Clusters (K)" }, yaxis: { title: "Inertia" } }}
                    height={260}
                  />
                </Surface>

                <Surface title="Silhouette score across K" subtitle="Higher values indicate better separation.">
                  <PlotlyChart
                    data={[
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        x: clustering.kmeans.sweep.map((r) => r.k),
                        y: clustering.kmeans.sweep.map((r) => r.silhouette),
                        line: { color: accent, width: 2 },
                        marker: { size: 6, color: accent },
                      },
                    ]}
                    layout={{ xaxis: { title: "Clusters (K)" }, yaxis: { title: "Silhouette" } }}
                    height={260}
                  />
                </Surface>
              </div>

              <Surface title="Clustering method comparison" subtitle={clustering.note}>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[13px]">
                    <thead>
                      <tr style={{ color: "var(--fp-text-secondary)" }}>
                        <th className="py-2 pr-4 font-medium">Method</th>
                        <th className="py-2 pr-4 font-medium">Clusters</th>
                        <th className="py-2 pr-4 font-medium">Noise</th>
                        <th className="py-2 pr-4 font-medium">Silhouette</th>
                        <th className="py-2 pr-4 font-medium">ARI</th>
                        <th className="py-2 font-medium">NMI</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        { label: "K-Means (best K)", row: clustering.kmeans.best },
                        { label: "DBSCAN (cosine)", row: clustering.dbscan.best },
                        { label: "Agglomerative (cosine)", row: clustering.agglomerative.best },
                      ].map(
                        ({ label, row }) =>
                          row && (
                            <tr key={label} style={{ borderTop: "1px solid var(--fp-divider)" }}>
                              <td className="py-2.5 pr-4 font-medium" style={{ color: "var(--fp-text)" }}>
                                {label}
                              </td>
                              <td className="py-2.5 pr-4">{row.n_clusters}</td>
                              <td className="py-2.5 pr-4">{row.noise_count}</td>
                              <td className="py-2.5 pr-4">{row.silhouette ?? "—"}</td>
                              <td className="py-2.5 pr-4">{row.ari ?? "—"}</td>
                              <td className="py-2.5">{row.nmi ?? "—"}</td>
                            </tr>
                          ),
                      )}
                    </tbody>
                  </table>
                </div>
              </Surface>
            </>
          )}
        </div>
      )}

      {/* TAB 4: Model performance */}
      {tab === "models" && classification && (
        <div className="space-y-6">
          {classification.status !== "ok" ? (
            <EmptyRequirement
              message={
                classification.message ??
                "Add another enrollment session to evaluate recognition across different sessions."
              }
              actionLabel="Add another session"
            />
          ) : (
            <>
              <Surface
                title={classification.evaluation_mode_label ?? "Model comparison"}
                subtitle={`Included: ${(classification.included_participants ?? []).join(", ") || "—"} (${classification.train_samples} train · ${classification.val_samples} val · ${classification.test_samples} test)`}
              >
                {classification.excluded_participants &&
                  classification.excluded_participants.length > 0 && (
                    <p
                      className="mb-4 text-[13px]"
                      style={{ color: "var(--fp-text-secondary)" }}
                    >
                      Excluded from cross-session evaluation:{" "}
                      {classification.excluded_participants
                        .map(
                          (e) =>
                            `${e.participant_code} (${e.session_count} ${e.session_count === 1 ? "session" : "sessions"})`,
                        )
                        .join(", ")}
                      .
                    </p>
                  )}
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[13px]">
                    <thead>
                      <tr style={{ color: "var(--fp-text-secondary)" }}>
                        <th className="py-2 pr-4 font-medium">Model</th>
                        <th className="py-2 pr-4 font-medium">Train</th>
                        <th className="py-2 pr-4 font-medium">Val</th>
                        <th className="py-2 pr-4 font-medium">Test</th>
                        <th className="py-2 pr-4 font-medium">Macro F1</th>
                        <th className="py-2 font-medium">Fit time</th>
                      </tr>
                    </thead>
                    <tbody>
                      {classification.models.map((m) => (
                        <tr key={m.name} style={{ borderTop: "1px solid var(--fp-divider)" }}>
                          <td className="py-2.5 pr-4 font-medium" style={{ color: "var(--fp-text)" }}>
                            {m.name}
                          </td>
                          <td className="py-2.5 pr-4">{m.train_accuracy.toFixed(3)}</td>
                          <td className="py-2.5 pr-4">
                            {m.val_accuracy != null ? m.val_accuracy.toFixed(3) : "—"}
                          </td>
                          <td className="py-2.5 pr-4">{m.test_accuracy.toFixed(3)}</td>
                          <td className="py-2.5 pr-4">{m.macro_f1.toFixed(3)}</td>
                          <td className="py-2.5">{m.train_duration_ms.toFixed(1)} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {classification.limitations && (
                  <p className="mt-4 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                    {classification.limitations}
                  </p>
                )}
              </Surface>

              {classification.models[0] && classification.labels && (
                <Surface title={`Confusion matrix — ${classification.models[0].name}`}>
                  <PlotlyChart
                    data={[
                      {
                        type: "heatmap",
                        x: classification.labels,
                        y: classification.labels,
                        z: classification.models[0].confusion_matrix,
                        colorscale: isDark
                          ? [
                              [0, "#1A1C20"],
                              [1, "#8FAEFF"],
                            ]
                          : [
                              [0, "#F0F2F5"],
                              [1, "#2859D9"],
                            ],
                      },
                    ]}
                    layout={{
                      xaxis: { title: "Predicted" },
                      yaxis: { title: "Actual" },
                      margin: { t: 16, b: 48, l: 56, r: 24 },
                    }}
                    height={280}
                  />
                </Surface>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 5: Verification */}
      {tab === "verification" && verification && (
        <div className="space-y-6">
          {verification.status !== "ok" ? (
            <EmptyRequirement
              message={
                verification.message ??
                "Add another enrollment session per participant to evaluate verification across sessions."
              }
              actionLabel="Add another session"
            />
          ) : (
            <>
              <div className="space-y-1.5">
                <div className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
                  {verification.evaluation_mode_label ?? "Cross-session verification"}
                </div>
                <p className="text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Included: {(verification.included_participants ?? []).join(", ") || "—"} ·{" "}
                  {verification.genuine_pair_count} genuine pairs ·{" "}
                  {verification.impostor_pair_count} impostor pairs · ROC-AUC{" "}
                  {verification.roc_auc?.toFixed(3)} · EER{" "}
                  {verification.eer != null ? `${(verification.eer * 100).toFixed(1)}%` : "—"}
                </p>
                {verification.excluded_participants &&
                  verification.excluded_participants.length > 0 && (
                    <p className="text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
                      Excluded:{" "}
                      {verification.excluded_participants
                        .map(
                          (e) =>
                            `${e.participant_code} (${e.session_count} ${e.session_count === 1 ? "session" : "sessions"} — requires at least 2 independent sessions)`,
                        )
                        .join(", ")}
                      .
                    </p>
                  )}
                {verification.independent_test && (
                  <p className="text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
                    Held-out {verification.independent_test.test_sessions} using{" "}
                    {verification.independent_test.calibration_sessions} threshold (
                    {verification.independent_test.calibration_threshold.toFixed(3)}): FAR{" "}
                    {(verification.independent_test.test_far * 100).toFixed(1)}% · FRR{" "}
                    {(verification.independent_test.test_frr * 100).toFixed(1)}% · TAR{" "}
                    {(verification.independent_test.test_tar * 100).toFixed(1)}%.
                  </p>
                )}
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                {verification.genuine_stats && verification.impostor_stats && (
                  <Surface title="Similarity score distributions">
                    <PlotlyChart
                      data={[
                        {
                          type: "bar",
                          name: "Genuine",
                          x: verification.genuine_stats.histogram.centers,
                          y: verification.genuine_stats.histogram.counts,
                          marker: { color: success, opacity: 0.65 },
                        },
                        {
                          type: "bar",
                          name: "Impostor",
                          x: verification.impostor_stats.histogram.centers,
                          y: verification.impostor_stats.histogram.counts,
                          marker: { color: errorColor, opacity: 0.65 },
                        },
                      ]}
                      layout={{
                        barmode: "overlay",
                        xaxis: { title: "Cosine similarity" },
                        yaxis: { title: "Pairs" },
                        legend: { orientation: "h", y: 1.15 },
                      }}
                      height={270}
                    />
                  </Surface>
                )}

                {verification.roc_curve && (
                  <Surface title={`ROC curve (AUC ${verification.roc_auc?.toFixed(3)})`}>
                    <PlotlyChart
                      data={[
                        {
                          type: "scatter",
                          mode: "lines",
                          name: "ROC",
                          x: verification.roc_curve.map((p) => p.fpr),
                          y: verification.roc_curve.map((p) => p.tpr),
                          line: { color: accent, width: 2.5 },
                        },
                        {
                          type: "scatter",
                          mode: "lines",
                          name: "Chance",
                          x: [0, 1],
                          y: [0, 1],
                          line: { color: secondary, dash: "dash", width: 1 },
                        },
                      ]}
                      layout={{
                        xaxis: { title: "False acceptance rate", range: [0, 1] },
                        yaxis: { title: "True acceptance rate", range: [0, 1.02] },
                        legend: { orientation: "h", y: 1.15 },
                      }}
                      height={270}
                    />
                  </Surface>
                )}
              </div>
              {verification.note && (
                <p className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  {verification.note}
                </p>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
