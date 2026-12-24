import { useCallback, useEffect, useState, type ChangeEvent } from "react";
import { PlotlyChart } from "@/components/PlotlyChart";
import {
  compareClassificationModelsApi,
  compareRegressionModelsApi,
  getModelLabHistory,
  getModelLabReadiness,
  getPipelineConfig,
  predictExperimentalApi,
  trainClassificationModel,
  trainRegressionModel,
} from "@/services/api";

export function ModelLabTab() {
  const [mode, setMode] = useState<"classification" | "regression">("classification");
  const [readiness, setReadiness] = useState<Record<string, unknown> | null>(null);
  const [history, setHistory] = useState<Array<Record<string, unknown>>>([]);

  // Classification configuration
  const [clsAlgo, setClsAlgo] = useState("svm");
  const [scaler, setScaler] = useState("none");
  const [featSel, setFeatSel] = useState("none");
  const [drMethod, setDrMethod] = useState("none");
  const [nComponents, setNComponents] = useState(8);
  const [strategy, setStrategy] = useState("auto");
  const [seed, setSeed] = useState(42);
  const [clsParamVal, setClsParamVal] = useState(1.0);

  // Regression configuration
  const [regAlgo, setRegAlgo] = useState("ridge");
  const [regAlpha, setRegAlpha] = useState(1.0);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clsResult, setClsResult] = useState<Record<string, unknown> | null>(null);
  const [clsCompare, setClsCompare] = useState<Record<string, unknown> | null>(null);
  const [regResult, setRegResult] = useState<Record<string, unknown> | null>(null);
  const [regCompare, setRegCompare] = useState<Record<string, unknown> | null>(null);

  const [predResult, setPredResult] = useState<Record<string, unknown> | null>(null);
  const [predError, setPredError] = useState<string | null>(null);

  const loadMeta = useCallback(async () => {
    const [r, h] = await Promise.all([getModelLabReadiness(), getModelLabHistory()]);
    setReadiness(r);
    setHistory(h.history ?? []);
  }, []);

  useEffect(() => {
    void loadMeta();
    void getPipelineConfig().then((cfg) => {
      if (typeof cfg.dr_method === "string" && cfg.dr_method !== "tsne") setDrMethod(cfg.dr_method);
      if (typeof cfg.n_components === "number") setNComponents(cfg.n_components);
      if (typeof cfg.random_seed === "number") setSeed(cfg.random_seed);
    });
  }, [loadMeta]);

  const buildClsParams = (): Record<string, unknown> => {
    if (clsAlgo === "knn") return { n_neighbors: Math.max(1, Math.round(clsParamVal)), metric: "cosine", weights: "distance" };
    if (clsAlgo === "logistic_regression") return { alpha: Math.max(0.01, clsParamVal) };
    if (clsAlgo === "svm") return { kernel: "rbf", C: Math.max(0.05, clsParamVal), gamma: "scale" };
    if (clsAlgo === "decision_tree") return { max_depth: Math.max(1, Math.round(clsParamVal)), min_samples_leaf: 1 };
    if (clsAlgo === "random_forest") return { n_estimators: Math.max(10, Math.round(clsParamVal * 40)), max_depth: 8 };
    return {};
  };

  const handleTrain = async () => {
    setBusy(true);
    setError(null);
    setPredResult(null);
    setPredError(null);
    try {
      if (mode === "classification") {
        const res = await trainClassificationModel({
          algorithm: clsAlgo,
          params: buildClsParams(),
          scaler,
          feature_selection: featSel,
          dr_method: drMethod,
          n_components: nComponents,
          strategy,
          random_seed: seed,
        });
        setClsResult(res);
      } else {
        const res = await trainRegressionModel({ algorithm: regAlgo, alpha: regAlpha });
        setRegResult(res);
      }
      await loadMeta();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Training failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleCompareAll = async () => {
    setBusy(true);
    setError(null);
    try {
      if (mode === "classification") {
        const res = await compareClassificationModelsApi({
          scaler,
          feature_selection: featSel,
          dr_method: drMethod,
          n_components: nComponents,
          strategy,
          random_seed: seed,
        });
        setClsCompare(res);
      } else {
        const res = await compareRegressionModelsApi(regAlpha);
        setRegCompare(res);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model comparison failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleReset = () => {
    setClsAlgo("svm");
    setScaler("none");
    setFeatSel("none");
    setDrMethod("none");
    setNComponents(8);
    setStrategy("auto");
    setSeed(42);
    setClsParamVal(1.0);
    setRegAlgo("ridge");
    setRegAlpha(1.0);
    setError(null);
  };

  const handleDemoUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    const expId = typeof clsResult?.experiment_id === "string" ? clsResult.experiment_id : null;
    if (!file || !expId) return;
    setPredError(null);
    setPredResult(null);
    try {
      const form = new FormData();
      form.append("experiment_id", expId);
      form.append("image", file, file.name);
      const res = await predictExperimentalApi(form);
      setPredResult(res);
    } catch (err) {
      setPredError(err instanceof Error ? err.message : "Prediction demo failed.");
    }
  };

  const spp = (readiness?.sessions_per_participant as Record<string, number> | undefined) ?? {};
  const elig2 = (readiness?.eligible_for_classification_2s as string[] | undefined) ?? [];
  const elig3 = (readiness?.eligible_for_3s_and_regression as string[] | undefined) ?? [];
  const cm = clsResult?.confusion_matrix as { labels: string[]; matrix: number[][] } | undefined;
  const regPoints = (regResult?.points as Array<{ actual: number; predicted: number; residual: number }> | undefined) ?? [];

  return (
    <div className="space-y-6">
      {/* Dataset Readiness Bar */}
      {readiness && (
        <section
          className="rounded-[16px] px-4 py-3 text-[13px]"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <strong style={{ color: "var(--fp-text)" }}>Dataset readiness:</strong>{" "}
              <span style={{ color: "var(--fp-text-secondary)" }}>
                {String(readiness.total_participants)} participants · {String(readiness.total_sessions)} sessions · {String(readiness.valid_sample_count)} valid samples
              </span>
            </div>
            <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              2+ sessions (classification): <strong style={{ color: "var(--fp-text)" }}>{elig2.length}</strong> · 3+ sessions (val/test &amp; regression): <strong style={{ color: "var(--fp-text)" }}>{elig3.length}</strong>
            </div>
          </div>
          {Object.keys(spp).length > 0 && (
            <div className="mt-1.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Sessions per participant: {Object.entries(spp).map(([k, v]) => `${k} (${v}s)`).join(" · ")}
            </div>
          )}
        </section>
      )}

      {/* Two-column Workspace: Controls | Results */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Controls */}
        <section
          className="space-y-4 rounded-[18px] p-5 lg:col-span-4"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div
            className="grid grid-cols-2 rounded-[10px] p-0.5 text-[12px] font-medium"
            style={{ backgroundColor: "var(--fp-surface-muted)" }}
          >
            {(["classification", "regression"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className="rounded-[8px] py-1.5 capitalize"
                style={{
                  backgroundColor: mode === m ? "var(--fp-surface)" : "transparent",
                  color: mode === m ? "var(--fp-text)" : "var(--fp-text-secondary)",
                }}
              >
                {m}
              </button>
            ))}
          </div>

          {mode === "classification" ? (
            <div className="space-y-3 text-[12px]">
              <div>
                <label style={{ color: "var(--fp-text-secondary)" }}>Algorithm</label>
                <select
                  value={clsAlgo}
                  onChange={(e) => setClsAlgo(e.target.value)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  <option value="knn">K-Nearest Neighbours</option>
                  <option value="logistic_regression">Logistic Regression</option>
                  <option value="svm">Support Vector Machine (RBF)</option>
                  <option value="decision_tree">Decision Tree</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="cosine_centroid">Cosine Centroid Baseline</option>
                </select>
              </div>

              <div>
                <label style={{ color: "var(--fp-text-secondary)" }}>Scaler (fit on train only)</label>
                <select
                  value={scaler}
                  onChange={(e) => setScaler(e.target.value)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  <option value="none">None (keep L2-normalized)</option>
                  <option value="standard">StandardScaler</option>
                  <option value="minmax">MinMaxScaler</option>
                  <option value="robust">RobustScaler</option>
                </select>
              </div>

              <div>
                <label style={{ color: "var(--fp-text-secondary)" }}>Feature selection (train only)</label>
                <select
                  value={featSel}
                  onChange={(e) => setFeatSel(e.target.value)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  <option value="none">None (all 128 dims)</option>
                  <option value="variance_threshold">Variance Threshold</option>
                  <option value="anova_f">ANOVA F-score (top 32)</option>
                </select>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label style={{ color: "var(--fp-text-secondary)" }}>Reduction</label>
                  <select
                    value={drMethod}
                    onChange={(e) => setDrMethod(e.target.value)}
                    className="mt-1 h-9 w-full rounded-[10px] px-2 outline-none"
                    style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                  >
                    <option value="none">None</option>
                    <option value="pca">PCA</option>
                    <option value="svd">TruncatedSVD</option>
                    <option value="lda">LDA</option>
                  </select>
                </div>
                <div>
                  <label style={{ color: "var(--fp-text-secondary)" }}>Components</label>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={nComponents}
                    onChange={(e) => setNComponents(Number(e.target.value) || 8)}
                    className="mt-1 h-9 w-full rounded-[10px] px-2 tabular-nums outline-none"
                    style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label style={{ color: "var(--fp-text-secondary)" }}>Key param</label>
                  <input
                    type="number"
                    step={0.5}
                    min={0.1}
                    value={clsParamVal}
                    onChange={(e) => setClsParamVal(Number(e.target.value) || 1)}
                    className="mt-1 h-9 w-full rounded-[10px] px-2 tabular-nums outline-none"
                    style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                  />
                </div>
                <div>
                  <label style={{ color: "var(--fp-text-secondary)" }}>Seed</label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value) || 42)}
                    className="mt-1 h-9 w-full rounded-[10px] px-2 tabular-nums outline-none"
                    style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                  />
                </div>
              </div>

              <div>
                <label style={{ color: "var(--fp-text-secondary)" }}>Session split strategy</label>
                <select
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  <option value="auto">Auto (best valid)</option>
                  <option value="two_session_exploratory">Two-session exploratory</option>
                  <option value="three_session_independent">Three-session train / val / test</option>
                </select>
              </div>
            </div>
          ) : (
            <div className="space-y-3 text-[12px]">
              <p style={{ color: "var(--fp-text-secondary)" }}>
                Predicts cross-session cosine similarity from brightness, contrast, sharpness, face ratio, yaw, pitch, and roll.
              </p>
              <div>
                <label style={{ color: "var(--fp-text-secondary)" }}>Regressor</label>
                <select
                  value={regAlgo}
                  onChange={(e) => setRegAlgo(e.target.value)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                >
                  <option value="ridge">Ridge Regression</option>
                  <option value="lasso">Lasso Regression</option>
                  <option value="linear_regression">Multiple Linear Regression</option>
                  <option value="mean_baseline">Mean Baseline</option>
                </select>
              </div>
              <div>
                <label style={{ color: "var(--fp-text-secondary)" }}>Regularization (α)</label>
                <input
                  type="number"
                  step={0.1}
                  min={0.001}
                  value={regAlpha}
                  onChange={(e) => setRegAlpha(Number(e.target.value) || 1.0)}
                  className="mt-1 h-9 w-full rounded-[10px] px-2.5 tabular-nums outline-none"
                  style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
                />
              </div>
            </div>
          )}

          <div className="flex flex-col gap-2 pt-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleTrain()}
              className="h-10 w-full rounded-[12px] text-[13px] font-medium disabled:opacity-45"
              style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
            >
              {busy ? "Training..." : "Train model"}
            </button>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleCompareAll()}
                className="h-9 rounded-[10px] text-[12px] font-medium disabled:opacity-45"
                style={{ backgroundColor: "var(--fp-selected-bg)", color: "var(--fp-accent)" }}
              >
                Compare all
              </button>
              <button
                type="button"
                onClick={handleReset}
                className="h-9 rounded-[10px] text-[12px] font-medium"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              >
                Reset
              </button>
            </div>
          </div>

          {error && <p className="text-[12px]" style={{ color: "var(--fp-error)" }}>{error}</p>}
        </section>

        {/* Results Panel */}
        <section
          className="space-y-5 rounded-[18px] p-5 lg:col-span-8"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          {mode === "classification" ? (
            <>
              {!clsResult && !clsCompare && (
                <div className="py-12 text-center text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Configure a session-aware pipeline and click <strong>Train model</strong> or <strong>Compare all</strong>.
                </div>
              )}

              {clsResult?.status === "insufficient_data" && (
                <p className="text-[14px]" style={{ color: "#B45309" }}>{String(clsResult.reason)}</p>
              )}

              {clsResult?.status === "ok" && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <h3 className="text-[16px] font-semibold" style={{ color: "var(--fp-text)" }}>
                        {String(clsResult.algorithm)} · {String(clsResult.strategy)}
                      </h3>
                      <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                        {String(clsResult.fit_diagnostic)}
                      </p>
                    </div>
                    <span className="text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
                      train={String(clsResult.train_duration_ms)} ms · pred={String(clsResult.predict_duration_ms)} ms
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-[12px] sm:grid-cols-4">
                    {[
                      ["Train accuracy", clsResult.train_accuracy],
                      ["Val accuracy", clsResult.val_accuracy ?? "N/A"],
                      ["Held-out accuracy", clsResult.test_accuracy],
                      ["Macro F1", clsResult.macro_f1],
                    ].map(([l, v]) => (
                      <div key={String(l)} className="rounded-[10px] px-3 py-2" style={{ backgroundColor: "var(--fp-bg)" }}>
                        <div style={{ color: "var(--fp-text-secondary)" }}>{String(l)}</div>
                        <div className="mt-0.5 text-[16px] font-semibold tabular-nums">{String(v)}</div>
                      </div>
                    ))}
                  </div>

                  {cm && (
                    <PlotlyChart
                      height={240}
                      data={[
                        {
                          type: "heatmap",
                          x: cm.labels,
                          y: cm.labels,
                          z: cm.matrix,
                          colorscale: "Blues",
                        },
                      ]}
                      layout={{
                        title: "Confusion Matrix (held-out session)",
                        xaxis: { title: "Predicted" },
                        yaxis: { title: "Actual" },
                      }}
                    />
                  )}

                  {/* Voluntary Experimental Prediction Demo */}
                  <div className="flex flex-wrap items-center justify-between gap-3 pt-3" style={{ borderTop: "1px solid var(--fp-divider)" }}>
                    <div className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                      Experimental closed-set demo (not production recognition or unknown-person rejection).
                    </div>
                    <label
                      className="cursor-pointer rounded-[9px] px-3 py-1.5 text-[12px] font-medium"
                      style={{ backgroundColor: "var(--fp-selected-bg)", color: "var(--fp-accent)" }}
                    >
                      Test photo
                      <input type="file" accept="image/*" onChange={(e) => void handleDemoUpload(e)} className="hidden" />
                    </label>
                  </div>
                  {predResult && (
                    <div className="rounded-[10px] px-3 py-2 text-[12px]" style={{ backgroundColor: "var(--fp-bg)" }}>
                      Predicted class: <strong>{String(predResult.predicted_class)}</strong>
                      {predResult.decision_score !== null ? ` · raw score: ${String(predResult.decision_score)}` : ""} · {String(predResult.latency_ms)} ms
                    </div>
                  )}
                  {predError && <p className="text-[12px]" style={{ color: "var(--fp-error)" }}>{predError}</p>}
                </div>
              )}

              {clsCompare?.status === "ok" && (() => {
                const models = (clsCompare.models as Array<Record<string, unknown>>) ?? [];
                return (
                  <div className="space-y-4 pt-3" style={{ borderTop: clsResult ? "1px solid var(--fp-divider)" : undefined }}>
                    <h3 className="text-[15px] font-semibold">
                      Model comparison (best by {String(clsCompare.selection_metric)}: {String(clsCompare.best_algorithm)})
                    </h3>
                    <div className="grid gap-4 lg:grid-cols-2">
                      <PlotlyChart
                        height={250}
                        showToolbar
                        exportName="modellab-cls-accuracy"
                        data={[
                          {
                            type: "bar",
                            name: "Train accuracy",
                            x: models.map((m) => String(m.algorithm)),
                            y: models.map((m) => Number(m.train_accuracy ?? 0)),
                            marker: { color: "#8B98A8" },
                          },
                          {
                            type: "bar",
                            name: "Held-out test accuracy",
                            x: models.map((m) => String(m.algorithm)),
                            y: models.map((m) => Number(m.test_accuracy ?? 0)),
                            marker: { color: "#2859D9" },
                          },
                        ]}
                        layout={{ barmode: "group", title: "Train vs Held-Out Accuracy", yaxis: { title: "Accuracy", range: [0, 1.08] } }}
                      />
                      <PlotlyChart
                        height={250}
                        showToolbar
                        exportName="modellab-cls-runtime"
                        data={[
                          {
                            type: "bar",
                            name: "Train time (ms)",
                            x: models.map((m) => String(m.algorithm)),
                            y: models.map((m) => Number(m.train_duration_ms ?? 0)),
                            marker: { color: "#18765B" },
                          },
                        ]}
                        layout={{ title: "Training Runtime (ms)", yaxis: { title: "ms" } }}
                      />
                    </div>
                    <details className="text-[12px]">
                      <summary className="cursor-pointer font-medium" style={{ color: "var(--fp-accent)" }}>
                        View detailed metrics table
                      </summary>
                      <div className="mt-2 overflow-x-auto">
                        <table className="w-full text-left">
                          <thead>
                            <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                              <th className="py-1.5 pr-3 font-medium">Model</th>
                              <th className="py-1.5 pr-3 font-medium">Val acc</th>
                              <th className="py-1.5 pr-3 font-medium">Test acc</th>
                              <th className="py-1.5 pr-3 font-medium">Macro P</th>
                              <th className="py-1.5 pr-3 font-medium">Macro R</th>
                              <th className="py-1.5 pr-3 font-medium">Macro F1</th>
                              <th className="py-1.5 font-medium">Train ms</th>
                            </tr>
                          </thead>
                          <tbody>
                            {models.map((m) => (
                              <tr key={String(m.algorithm)} style={{ borderBottom: "1px solid var(--fp-divider)" }}>
                                <td className="py-1.5 pr-3 font-medium">{String(m.algorithm)}</td>
                                <td className="py-1.5 pr-3 tabular-nums">{String(m.val_accuracy ?? "N/A")}</td>
                                <td className="py-1.5 pr-3 tabular-nums">{String(m.test_accuracy)}</td>
                                <td className="py-1.5 pr-3 tabular-nums">{String(m.macro_precision)}</td>
                                <td className="py-1.5 pr-3 tabular-nums">{String(m.macro_recall)}</td>
                                <td className="py-1.5 pr-3 tabular-nums">{String(m.macro_f1)}</td>
                                <td className="py-1.5 tabular-nums">{String(m.train_duration_ms)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </details>
                  </div>
                );
              })()}
            </>
          ) : (
            <>
              {!regResult && !regCompare && (
                <div className="py-12 text-center text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
                  Requires ≥ 3 independent sessions per participant (Session 1 reference, Session 2 train, Session 3+ test).
                </div>
              )}
              {(regResult?.status === "insufficient_data" || regCompare?.status === "insufficient_data") && (
                <p className="text-[14px]" style={{ color: "#B45309" }}>
                  {String(regResult?.reason ?? regCompare?.reason)}
                </p>
              )}
              {regResult?.status === "ok" && (
                <div className="space-y-4">
                  <div className="grid grid-cols-3 gap-3 text-[12px]">
                    {[
                      ["MAE", regResult.mae],
                      ["RMSE", regResult.rmse],
                      ["R²", regResult.r2],
                    ].map(([l, v]) => (
                      <div key={String(l)} className="rounded-[10px] px-3 py-2" style={{ backgroundColor: "var(--fp-bg)" }}>
                        <div style={{ color: "var(--fp-text-secondary)" }}>{String(l)}</div>
                        <div className="mt-0.5 text-[16px] font-semibold tabular-nums">{String(v)}</div>
                      </div>
                    ))}
                  </div>
                  <PlotlyChart
                    height={250}
                    data={[
                      {
                        type: "scatter",
                        mode: "markers",
                        x: regPoints.map((p) => p.actual),
                        y: regPoints.map((p) => p.predicted),
                        marker: { size: 7, color: "#2859D9" },
                      },
                    ]}
                    layout={{ title: "Predicted vs Actual Similarity", xaxis: { title: "Actual" }, yaxis: { title: "Predicted" } }}
                  />
                  <p className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                    {String(regResult.limitation_note)}
                  </p>
                </div>
              )}
              {regCompare?.status === "ok" && (() => {
                const rmodels = (regCompare.models as Array<Record<string, unknown>>) ?? [];
                return (
                  <div className="space-y-4 pt-2">
                    <div className="grid gap-4 lg:grid-cols-2">
                      <PlotlyChart
                        height={240}
                        showToolbar
                        exportName="modellab-reg-errors"
                        data={[
                          {
                            type: "bar",
                            name: "MAE",
                            x: rmodels.map((m) => String(m.algorithm)),
                            y: rmodels.map((m) => Number(m.mae ?? 0)),
                            marker: { color: "#2859D9" },
                          },
                          {
                            type: "bar",
                            name: "RMSE",
                            x: rmodels.map((m) => String(m.algorithm)),
                            y: rmodels.map((m) => Number(m.rmse ?? 0)),
                            marker: { color: "#8B98A8" },
                          },
                        ]}
                        layout={{ barmode: "group", title: "MAE & RMSE Comparison", yaxis: { title: "Error" } }}
                      />
                      <PlotlyChart
                        height={240}
                        showToolbar
                        exportName="modellab-reg-r2"
                        data={[
                          {
                            type: "bar",
                            x: rmodels.map((m) => String(m.algorithm)),
                            y: rmodels.map((m) => Number(m.r2 ?? 0)),
                            marker: { color: rmodels.map((m) => (Number(m.r2 ?? 0) < 0 ? "#C73636" : "#18765B")) },
                          },
                        ]}
                        layout={{
                          title: "R² Score (Zero Baseline Shown)",
                          yaxis: { title: "R²", zeroline: true, zerolinewidth: 2, zerolinecolor: "#626873" },
                        }}
                      />
                    </div>
                  </div>
                );
              })()}
            </>
          )}
        </section>
      </div>

      {/* Experiment History */}
      {history.length > 0 && (
        <section
          className="rounded-[16px] p-4"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="mb-2 text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Experiment history
          </h3>
          <div className="overflow-x-auto text-[12px]">
            <table className="w-full text-left">
              <thead>
                <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                  <th className="py-1.5 pr-3 font-medium">ID</th>
                  <th className="py-1.5 pr-3 font-medium">Mode</th>
                  <th className="py-1.5 pr-3 font-medium">Algorithm</th>
                  <th className="py-1.5 pr-3 font-medium">Score</th>
                  <th className="py-1.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {history.slice(0, 10).map((h) => (
                  <tr key={String(h.experiment_id)} style={{ borderBottom: "1px solid var(--fp-divider)" }}>
                    <td className="py-1.5 pr-3 font-mono">{String(h.experiment_id)}</td>
                    <td className="py-1.5 pr-3 capitalize">{String(h.mode)}</td>
                    <td className="py-1.5 pr-3">{String(h.algorithm)}</td>
                    <td className="py-1.5 pr-3 tabular-nums">
                      {h.mode === "classification" ? `acc=${String(h.test_accuracy)} / F1=${String(h.macro_f1)}` : `MAE=${String(h.mae)} / R²=${String(h.r2)}`}
                    </td>
                    <td className="py-1.5" style={{ color: h.stale ? "#B45309" : "var(--fp-success)" }}>
                      {h.stale ? "Stale" : "Current"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
