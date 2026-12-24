import { useCallback, useEffect, useState } from "react";
import { RotateCcw, Undo2 } from "lucide-react";
import { PlotlyChart } from "@/components/PlotlyChart";
import { getResearchDiagnostics, previewPreprocessing } from "@/services/api";

interface StatsObj {
  count: number;
  missing: number;
  mean: number | null;
  median: number | null;
  std: number | null;
  iqr: number | null;
  min: number | null;
  max: number | null;
  skewness: number | null;
}

interface HistObj {
  centers: number[];
  counts: number[];
}

interface AppliedOp {
  step: number;
  type: string;
  feature?: string;
  strategy?: string;
  method?: string;
  formula?: string;
  affected?: number;
  removed?: number;
}

interface DiagnosticsPayload {
  status: string;
  numeric_features: string[];
  categorical_features: string[];
  missing_values: Record<string, number>;
  duplicate_exact_count: number;
  duplicate_near_count: number;
  zero_variance_features: string[];
  non_finite_values: Record<string, number>;
  outliers: {
    feature: string;
    method: string;
    threshold: number;
    flagged_count: number;
    total_evaluated: number;
    lower_bound: number | null;
    upper_bound: number | null;
    flagged_samples: Array<{
      sample_id: string;
      participant_code: string;
      session_code: string;
      pose_category: string;
      value: number | null;
    }>;
    note?: string;
  };
}

interface PreviewPayload {
  status: string;
  original_row_count: number;
  working_row_count: number;
  removed_rows: number;
  applied_operations: AppliedOp[];
  warnings: string[];
  preview_feature: string;
  original_stats: StatsObj;
  transformed_stats: StatsObj;
  original_histogram: HistObj;
  transformed_histogram: HistObj;
  original_values?: number[];
  transformed_values?: number[];
  formula: string | null;
  affected_samples: number;
  descriptive_notice: string;
  encoding_preview: {
    feature: string;
    method: string;
    columns?: string[];
    mapping?: Record<string, number>;
  } | null;
}

export function PreprocessingTab() {
  const [diag, setDiag] = useState<DiagnosticsPayload | null>(null);
  const [preview, setPreview] = useState<PreviewPayload | null>(null);
  const [operations, setOperations] = useState<Array<Record<string, unknown>>>([]);
  const [feature, setFeature] = useState("sharpness");
  const [transformMethod, setTransformMethod] = useState("minmax");
  const [imputeStrategy, setImputeStrategy] = useState("median");
  const [outlierMethod, setOutlierMethod] = useState<"iqr" | "zscore">("iqr");
  const [outlierThreshold, setOutlierThreshold] = useState(1.5);
  const [busy, setBusy] = useState(false);

  const loadDiagnostics = useCallback(async () => {
    try {
      const res = (await getResearchDiagnostics({
        outlierFeature: feature,
        outlierMethod,
        outlierThreshold,
      })) as unknown as DiagnosticsPayload;
      setDiag(res);
    } catch {
      // Non-fatal
    }
  }, [feature, outlierMethod, outlierThreshold]);

  const runPreview = useCallback(
    async (ops: Array<Record<string, unknown>>, feat = feature) => {
      setBusy(true);
      try {
        const res = (await previewPreprocessing({
          operations: ops,
          preview_feature: feat,
        })) as unknown as PreviewPayload;
        setPreview(res);
      } finally {
        setBusy(false);
      }
    },
    [feature],
  );

  useEffect(() => {
    void loadDiagnostics();
  }, [loadDiagnostics]);

  useEffect(() => {
    void runPreview(operations, feature);
  }, [operations, feature, runPreview]);

  const pushOp = (op: Record<string, unknown>) => {
    setOperations((prev) => [...prev, op]);
  };

  const undoLast = () => {
    setOperations((prev) => prev.slice(0, -1));
  };

  const resetAll = () => {
    setOperations([]);
  };

  if (diag?.status === "empty") {
    return (
      <div
        className="rounded-[20px] p-10 text-center"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <p className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
          Experimental dataset is empty.
        </p>
        <p className="mt-1.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
          Copy your consented V1 dataset or enroll a profile inside the Dataset tab first.
        </p>
      </div>
    );
  }

  const numericFeatures = diag?.numeric_features ?? [
    "quality_score",
    "brightness",
    "contrast",
    "sharpness",
    "yaw",
    "pitch",
    "roll",
  ];

  return (
    <div className="space-y-6">
      {/* Action Controls: Undo / Reset */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-[16px] px-4 py-3 text-[13px]"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div style={{ color: "var(--fp-text-secondary)" }}>
          Original rows: <strong style={{ color: "var(--fp-text)" }}>{preview?.original_row_count ?? "—"}</strong>
          {" · "}Working rows: <strong style={{ color: "var(--fp-text)" }}>{preview?.working_row_count ?? "—"}</strong>
          {" · "}Steps applied: <strong style={{ color: "var(--fp-text)" }}>{operations.length}</strong>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={operations.length === 0 || busy}
            onClick={undoLast}
            className="inline-flex h-9 items-center gap-1.5 rounded-[10px] px-3 text-[12px] font-medium disabled:opacity-40"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            <Undo2 className="h-3.5 w-3.5" />
            Undo
          </button>
          <button
            type="button"
            disabled={operations.length === 0 || busy}
            onClick={resetAll}
            className="inline-flex h-9 items-center gap-1.5 rounded-[10px] px-3 text-[12px] font-medium disabled:opacity-40"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset workspace
          </button>
        </div>
      </div>

      {/* Controls Grid: Data Cleaning + Transformation */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Cleaning & Outlier Lab */}
        <section
          className="space-y-4 rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div>
            <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Data cleaning &amp; outlier inspection
            </h2>
            <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Reversible operations on the working copy only. Original biometric records are never modified.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3 text-[13px]">
            <div>
              <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                Feature
              </label>
              <select
                value={feature}
                onChange={(e) => setFeature(e.target.value)}
                className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              >
                {numericFeatures.map((f) => (
                  <option key={f} value={f}>
                    {f.replace(/_/g, " ")}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                Missing-value strategy
              </label>
              <select
                value={imputeStrategy}
                onChange={(e) => setImputeStrategy(e.target.value)}
                className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              >
                <option value="median">Median imputation</option>
                <option value="mean">Mean imputation</option>
                <option value="mode">Mode imputation</option>
                <option value="drop_rows">Exclude rows</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => pushOp({ type: "impute_missing", feature, strategy: imputeStrategy })}
              className="h-9 rounded-[10px] px-3.5 text-[12px] font-medium"
              style={{ backgroundColor: "var(--fp-selected-bg)", color: "var(--fp-accent)" }}
            >
              Apply imputation
            </button>
            <button
              type="button"
              onClick={() => pushOp({ type: "drop_duplicates" })}
              className="h-9 rounded-[10px] px-3.5 text-[12px] font-medium"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              Remove duplicates ({diag?.duplicate_exact_count ?? 0})
            </button>
          </div>

          <div className="pt-3" style={{ borderTop: "1px solid var(--fp-divider)" }}>
            <div className="grid grid-cols-2 gap-3 text-[13px]">
              <div>
                <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Outlier method
                </label>
                <select
                  value={outlierMethod}
                  onChange={(e) => {
                    const m = e.target.value as "iqr" | "zscore";
                    setOutlierMethod(m);
                    setOutlierThreshold(m === "iqr" ? 1.5 : 3.0);
                  }}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  <option value="iqr">IQR rule</option>
                  <option value="zscore">Z-score rule</option>
                </select>
              </div>
              <div>
                <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                  {outlierMethod === "iqr" ? "IQR multiplier" : "Z-score threshold"}
                </label>
                <input
                  type="number"
                  step={0.1}
                  min={0.5}
                  max={6}
                  value={outlierThreshold}
                  onChange={(e) => setOutlierThreshold(Number(e.target.value) || 1.5)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 tabular-nums outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                />
              </div>
            </div>

            {diag?.outliers && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[12px]">
                <span style={{ color: "var(--fp-text-secondary)" }}>
                  Flagged: <strong style={{ color: "var(--fp-text)" }}>{diag.outliers.flagged_count}</strong> / {diag.outliers.total_evaluated}
                  {diag.outliers.lower_bound !== null && diag.outliers.upper_bound !== null
                    ? ` (bounds ${diag.outliers.lower_bound} to ${diag.outliers.upper_bound})`
                    : ""}
                </span>
                <button
                  type="button"
                  disabled={diag.outliers.flagged_count === 0}
                  onClick={() =>
                    pushOp({
                      type: "drop_outliers",
                      feature,
                      method: outlierMethod,
                      threshold: outlierThreshold,
                    })
                  }
                  className="h-8 rounded-[9px] px-3 text-[12px] font-medium disabled:opacity-40"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  Exclude flagged
                </button>
              </div>
            )}
          </div>
        </section>

        {/* Normalization & Transformation Lab */}
        <section
          className="space-y-4 rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div>
            <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Normalization &amp; transformation
            </h2>
            <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Descriptive previews only — supervised models must fit scalers exclusively on training splits.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3 text-[13px]">
            <div>
              <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                Scaling method
              </label>
              <select
                value={transformMethod}
                onChange={(e) => setTransformMethod(e.target.value)}
                className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              >
                <option value="minmax">Min-Max scaling [0, 1]</option>
                <option value="zscore">Z-score standardization</option>
                <option value="robust">Robust scaling (IQR)</option>
                <option value="log1p">Log transform ln(1 + x)</option>
              </select>
            </div>
            <div className="flex items-end">
              <button
                type="button"
                onClick={() => pushOp({ type: "transform_feature", feature, method: transformMethod })}
                className="h-9 w-full rounded-[10px] text-[12px] font-medium"
                style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
              >
                Apply transformation
              </button>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pt-2" style={{ borderTop: "1px solid var(--fp-divider)" }}>
            <button
              type="button"
              onClick={() => pushOp({ type: "encode_categorical", feature: "pose_category", method: "onehot" })}
              className="h-9 rounded-[10px] px-3 text-[12px] font-medium"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              Preview one-hot pose encoding
            </button>
            <button
              type="button"
              onClick={() => pushOp({ type: "encode_categorical", feature: "pose_category", method: "label" })}
              className="h-9 rounded-[10px] px-3 text-[12px] font-medium"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              Preview label pose encoding
            </button>
          </div>

          {preview?.formula && (
            <div
              className="rounded-[10px] px-3 py-2 text-[12px]"
              style={{ backgroundColor: "var(--fp-bg)", color: "var(--fp-text)" }}
            >
              Formula: <span className="font-mono">{preview.formula}</span>
              <span className="ml-2" style={{ color: "var(--fp-text-secondary)" }}>
                ({preview.affected_samples} samples affected)
              </span>
            </div>
          )}

          {preview?.encoding_preview && (
            <div
              className="rounded-[10px] px-3 py-2 text-[12px]"
              style={{ backgroundColor: "var(--fp-bg)", color: "var(--fp-text-secondary)" }}
            >
              {preview.encoding_preview.method === "onehot"
                ? `One-hot columns: ${preview.encoding_preview.columns?.join(", ")}`
                : `Label map: ${Object.entries(preview.encoding_preview.mapping ?? {}).map(([k, v]) => `${k}=${v}`).join(", ")}`}
            </div>
          )}
        </section>
      </div>

      {/* Side-by-side Original vs Transformed Distributions */}
      {preview && (
        <section className="grid gap-5 lg:grid-cols-2">
          <div
            className="rounded-[18px] p-4"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Original · {preview.preview_feature.replace(/_/g, " ")}
            </h3>
            <p className="mt-0.5 text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
              mean={preview.original_stats.mean ?? "—"} · std={preview.original_stats.std ?? "—"} · median={preview.original_stats.median ?? "—"} · skew={preview.original_stats.skewness ?? "—"}
            </p>
            <PlotlyChart
              height={220}
              showToolbar
              exportName="preprocess-original"
              data={[
                {
                  type: "bar",
                  x: preview.original_histogram.centers,
                  y: preview.original_histogram.counts,
                  marker: { color: "#626873" },
                },
              ]}
              layout={{ margin: { t: 16, r: 12, b: 38, l: 42 }, xaxis: { title: preview.preview_feature }, yaxis: { title: "Count" } }}
            />
          </div>

          <div
            className="rounded-[18px] p-4"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Working / Transformed · {preview.preview_feature.replace(/_/g, " ")}
            </h3>
            <p className="mt-0.5 text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
              mean={preview.transformed_stats.mean ?? "—"} · std={preview.transformed_stats.std ?? "—"} · median={preview.transformed_stats.median ?? "—"} · skew={preview.transformed_stats.skewness ?? "—"}
            </p>
            <PlotlyChart
              height={220}
              showToolbar
              exportName="preprocess-transformed"
              data={[
                {
                  type: "bar",
                  x: preview.transformed_histogram.centers,
                  y: preview.transformed_histogram.counts,
                  marker: { color: "#2859D9" },
                },
              ]}
              layout={{ margin: { t: 16, r: 12, b: 38, l: 42 }, xaxis: { title: preview.preview_feature }, yaxis: { title: "Count" } }}
            />
          </div>

          {(preview.original_values?.length ?? 0) > 0 && (
            <div
              className="rounded-[18px] p-4 lg:col-span-2"
              style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
            >
              <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
                Before &amp; after box plots · {preview.preview_feature.replace(/_/g, " ")}
              </h3>
              <PlotlyChart
                height={210}
                showToolbar
                exportName="preprocess-boxplot"
                data={[
                  {
                    type: "box",
                    name: "Original",
                    y: preview.original_values ?? [],
                    marker: { color: "#626873" },
                  },
                  {
                    type: "box",
                    name: "Working / Transformed",
                    y: preview.transformed_values ?? [],
                    marker: { color: "#2859D9" },
                  },
                ]}
                layout={{ margin: { t: 16, r: 12, b: 32, l: 48 }, yaxis: { title: preview.preview_feature } }}
              />
            </div>
          )}
        </section>
      )}

      {/* Warnings & Transformation History */}
      {preview && preview.warnings.length > 0 && (
        <p className="text-[12px]" style={{ color: "#B45309" }}>
          {preview.warnings.join(" · ")}
        </p>
      )}

      {preview && preview.applied_operations.length > 0 && (
        <section
          className="rounded-[16px] p-4"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Transformation history
          </h3>
          <ol className="mt-2 space-y-1 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            {preview.applied_operations.map((op) => (
              <li key={op.step}>
                {op.step}. <strong style={{ color: "var(--fp-text)" }}>{op.type}</strong>
                {op.feature ? ` · ${op.feature}` : ""}
                {op.method ? ` (${op.method})` : op.strategy ? ` (${op.strategy})` : ""}
                {op.removed !== undefined ? ` — removed ${op.removed}` : op.affected !== undefined ? ` — ${op.affected} samples` : ""}
              </li>
            ))}
          </ol>
        </section>
      )}
    </div>
  );
}
