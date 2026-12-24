import { useCallback, useEffect, useState } from "react";
import { PlotlyChart } from "@/components/PlotlyChart";
import {
  compareDrAlgorithms,
  getFeatureExtraction,
  getInteractionFeatures,
  getPipelineConfig,
  runDimensionalityReduction,
  runFeatureSelection,
  savePipelineConfig,
} from "@/services/api";

type DrAlgo = "pca" | "lda" | "svd" | "tsne";

interface DrPoint {
  sample_id: string;
  participant_code: string;
  session_code: string;
  pose_category: string;
  x: number | null;
  y: number | null;
  z: number | null;
}

interface DrResult {
  status: string;
  algorithm: string;
  supervised?: boolean;
  reason?: string;
  purpose?: string;
  notice?: string;
  formula?: string;
  input_dims?: number;
  output_dims?: number;
  max_valid_components?: number;
  explained_variance_ratios?: number[] | null;
  cumulative_explained_variance?: number[] | null;
  explained_variance_sum?: number | null;
  components_for_90?: number | null;
  components_for_95?: number | null;
  reconstruction_error?: number | null;
  relative_reconstruction_error?: number | null;
  full_spectrum?: number[];
  squared_energy_ratio?: number | null;
  perplexity_used?: number;
  runtime_ms?: number;
  points?: DrPoint[];
}

export function FeatureEngineeringTab() {
  const [extraction, setExtraction] = useState<Record<string, unknown> | null>(null);
  const [interactions, setInteractions] = useState<Record<string, unknown> | null>(null);

  const [selMethod, setSelMethod] = useState("variance_threshold");
  const [selThreshold, setSelThreshold] = useState(0.01);
  const [selTopK, setSelTopK] = useState(6);
  const [selection, setSelection] = useState<Record<string, unknown> | null>(null);

  const [algo, setAlgo] = useState<DrAlgo>("pca");
  const [nComponents, setNComponents] = useState(3);
  const [perplexity, setPerplexity] = useState(15);
  const [colorBy, setColorBy] = useState<"participant_code" | "session_code">("participant_code");
  const [drResult, setDrResult] = useState<DrResult | null>(null);
  const [drBusy, setDrBusy] = useState(false);

  const [cmpResult, setCmpResult] = useState<Record<string, unknown> | null>(null);
  const [cmpBusy, setCmpBusy] = useState(false);

  const [prepMethod, setPrepMethod] = useState("none");
  const [seed, setSeed] = useState(42);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    void getFeatureExtraction().then(setExtraction);
    void getInteractionFeatures().then(setInteractions);
    void getPipelineConfig().then((cfg) => {
      if (typeof cfg.feature_selection_method === "string") setSelMethod(cfg.feature_selection_method);
      if (typeof cfg.preprocessing_method === "string") setPrepMethod(cfg.preprocessing_method);
      if (typeof cfg.dr_method === "string") setAlgo(cfg.dr_method as DrAlgo);
      if (typeof cfg.n_components === "number") setNComponents(cfg.n_components);
      if (typeof cfg.random_seed === "number") setSeed(cfg.random_seed);
    });
  }, []);

  const executeSelection = useCallback(async () => {
    const res = await runFeatureSelection({
      method: selMethod,
      variance_threshold: selMethod === "variance_threshold" ? selThreshold : 0.01,
      correlation_threshold: selMethod === "correlation_redundancy" ? selThreshold : 0.85,
      top_k: selTopK,
    });
    setSelection(res);
  }, [selMethod, selThreshold, selTopK]);

  useEffect(() => {
    void executeSelection();
  }, [executeSelection]);

  const runDr = useCallback(async () => {
    setDrBusy(true);
    try {
      const res = (await runDimensionalityReduction({
        algorithm: algo,
        n_components: nComponents,
        perplexity,
        random_state: seed,
      })) as unknown as DrResult;
      setDrResult(res);
    } finally {
      setDrBusy(false);
    }
  }, [algo, nComponents, perplexity, seed]);

  useEffect(() => {
    void runDr();
    // Initial default PCA projection on tab open
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runComparison = async () => {
    setCmpBusy(true);
    try {
      const res = await compareDrAlgorithms({ nComponents: 2, perplexity, randomState: seed });
      setCmpResult(res);
    } finally {
      setCmpBusy(false);
    }
  };

  const handleSaveConfig = async () => {
    await savePipelineConfig({
      feature_selection_method: selMethod,
      preprocessing_method: prepMethod,
      dr_method: algo,
      n_components: nComponents,
      random_seed: seed,
    });
    setSavedNotice("Pipeline configuration saved for Phase 6.4.");
    window.setTimeout(() => setSavedNotice(null), 3000);
  };

  const handleResetConfig = () => {
    setSelMethod("variance_threshold");
    setPrepMethod("none");
    setAlgo("pca");
    setNComponents(3);
    setPerplexity(15);
    setSeed(42);
    setSavedNotice(null);
  };

  const stages = (extraction?.pipeline_stages as Array<{ stage: string; detail: string }> | undefined) ?? [];
  const summary = (extraction?.analytical_summary as Record<string, unknown> | undefined) ?? {};
  const interactionList = (interactions?.features as Array<Record<string, unknown>> | undefined) ?? [];
  const selScores = (selection?.scores as Array<{ feature: string; selected: boolean; score: number | null; p_value?: number | null }> | undefined) ?? [];
  const cmpRows = (cmpResult?.rows as Array<Record<string, unknown>> | undefined) ?? [];

  const points = drResult?.points ?? [];
  const groupKeys = Array.from(new Set(points.map((p) => p[colorBy])));
  const has3D = points.some((p) => p.z !== null);

  return (
    <div className="space-y-6">
      {/* 1. Feature Extraction Overview */}
      <section
        className="space-y-4 rounded-[18px] p-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div>
          <h2 className="text-[16px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Feature extraction pipeline
          </h2>
          <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Image → Detection → Facial alignment → SFace embedding → 128-D L2-normalized representation
          </p>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-5">
          {stages.map((st, idx) => (
            <div
              key={st.stage}
              className="rounded-[12px] p-3 text-[12px]"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              <div className="font-semibold" style={{ color: "var(--fp-accent)" }}>
                {idx + 1}. {st.stage}
              </div>
              <p className="mt-1 leading-snug" style={{ color: "var(--fp-text-secondary)" }}>
                {st.detail}
              </p>
            </div>
          ))}
        </div>

        {extraction?.status === "ok" && (
          <div className="grid grid-cols-2 gap-3 text-[12px] sm:grid-cols-4">
            {[
              ["Head orientation mag (mean)", summary.head_orientation_magnitude_mean],
              ["Nearest-neighbour sim (mean)", summary.nearest_neighbor_similarity_mean],
              ["Cross-session dist (mean)", summary.cross_session_cosine_distance_mean],
              ["Quality std / IQR", `${summary.sample_quality_std ?? "—"} / ${summary.sample_quality_iqr ?? "—"}`],
            ].map(([label, val]) => (
              <div key={String(label)} className="rounded-[10px] px-3 py-2" style={{ backgroundColor: "var(--fp-bg)" }}>
                <div style={{ color: "var(--fp-text-secondary)" }}>{String(label)}</div>
                <div className="mt-0.5 text-[14px] font-semibold tabular-nums" style={{ color: "var(--fp-text)" }}>
                  {val === null || val === undefined ? "—" : String(val)}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 2. Feature Selection & Interaction Features */}
      <div className="grid gap-5 lg:grid-cols-2">
        <section
          className="space-y-4 rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
                Feature selection
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
                {Boolean(selection?.supervised) ? "Supervised (exploratory only)" : "Unsupervised"} · {String(selection?.selected_count ?? 0)} / {String(selection?.original_count ?? 0)} selected
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-[12px]">
            <select
              value={selMethod}
              onChange={(e) => {
                const m = e.target.value;
                setSelMethod(m);
                setSelThreshold(m === "correlation_redundancy" ? 0.85 : 0.01);
              }}
              aria-label="Feature selection method"
              className="h-9 rounded-[10px] px-2.5 outline-none"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              <option value="variance_threshold">Variance Threshold</option>
              <option value="correlation_redundancy">Correlation redundancy</option>
              <option value="anova_f">ANOVA F-score (supervised)</option>
              <option value="manual">Manual subset</option>
            </select>

            {selMethod === "anova_f" ? (
              <input
                type="number"
                min={1}
                max={12}
                value={selTopK}
                onChange={(e) => setSelTopK(Number(e.target.value) || 6)}
                aria-label="Top K features"
                className="h-9 rounded-[10px] px-2.5 tabular-nums outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              />
            ) : (
              <input
                type="number"
                step={0.05}
                min={0}
                max={1}
                value={selThreshold}
                onChange={(e) => setSelThreshold(Number(e.target.value) || 0)}
                aria-label="Selection threshold"
                className="h-9 rounded-[10px] px-2.5 tabular-nums outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              />
            )}
          </div>

          {selScores.length > 0 && (
            <div className="max-h-[210px] overflow-y-auto text-[12px]">
              <table className="w-full text-left">
                <thead>
                  <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                    <th className="py-1.5 font-medium">Feature</th>
                    <th className="py-1.5 font-medium">Status</th>
                    <th className="py-1.5 font-medium">Score</th>
                  </tr>
                </thead>
                <tbody>
                  {selScores.map((row) => (
                    <tr key={row.feature} style={{ borderBottom: "1px solid var(--fp-divider)" }}>
                      <td className="py-1.5">{row.feature.replace(/_/g, " ")}</td>
                      <td
                        className="py-1.5 font-medium"
                        style={{ color: row.selected ? "var(--fp-success)" : "var(--fp-text-secondary)" }}
                      >
                        {row.selected ? "Selected" : "Excluded"}
                      </td>
                      <td className="py-1.5 tabular-nums">{row.score ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* Interaction Features */}
        <section
          className="space-y-4 rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div>
            <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Interaction &amp; derived features
            </h2>
            <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Kept separate from 128-D identity-classification features by default.
            </p>
          </div>
          <div className="space-y-2.5 text-[12px]">
            {interactionList.map((feat) => (
              <div
                key={String(feat.key)}
                className="rounded-[12px] p-3"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold" style={{ color: "var(--fp-text)" }}>
                    {String(feat.label)}
                  </span>
                  <span className="font-mono text-[11px]" style={{ color: "var(--fp-accent)" }}>
                    {String(feat.formula)}
                  </span>
                </div>
                <p className="mt-1" style={{ color: "var(--fp-text-secondary)" }}>
                  {String(feat.explanation)}
                </p>
                <div className="mt-1.5 tabular-nums" style={{ color: "var(--fp-text)" }}>
                  mean={String(feat.mean ?? "—")} · std={String(feat.std ?? "—")} · median={String(feat.median ?? "—")} · max={String(feat.max ?? "—")}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* 3. Interactive Dimensionality Reduction */}
      <section
        className="space-y-4 rounded-[18px] p-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Dimensionality reduction laboratory
            </h2>
            <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              {drResult?.formula ?? "Compare centered PCA, supervised LDA, uncentered TruncatedSVD, and exploratory t-SNE."}
            </p>
          </div>
          <button
            type="button"
            disabled={drBusy}
            onClick={() => void runDr()}
            className="h-9 rounded-[10px] px-4 text-[13px] font-medium disabled:opacity-45"
            style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
          >
            {drBusy ? "Running..." : "Run experiment"}
          </button>
        </div>

        <div className="grid gap-3 text-[12px] sm:grid-cols-4">
          <div>
            <label style={{ color: "var(--fp-text-secondary)" }}>Algorithm</label>
            <select
              value={algo}
              onChange={(e) => setAlgo(e.target.value as DrAlgo)}
              className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              <option value="pca">PCA (unsupervised)</option>
              <option value="lda">LDA (supervised exploratory)</option>
              <option value="svd">TruncatedSVD (uncentered)</option>
              <option value="tsne">t-SNE (exploratory only)</option>
            </select>
          </div>

          <div>
            <label style={{ color: "var(--fp-text-secondary)" }}>Components: {nComponents}</label>
            <input
              type="range"
              min={1}
              max={algo === "tsne" ? 3 : 20}
              value={nComponents}
              onChange={(e) => setNComponents(Number(e.target.value))}
              className="mt-2.5 w-full accent-[#2859D9]"
            />
          </div>

          {algo === "tsne" ? (
            <div>
              <label style={{ color: "var(--fp-text-secondary)" }}>Perplexity</label>
              <input
                type="number"
                min={2}
                max={80}
                value={perplexity}
                onChange={(e) => setPerplexity(Number(e.target.value) || 15)}
                className="mt-1 h-9 w-full rounded-[10px] px-2.5 tabular-nums outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              />
            </div>
          ) : (
            <div>
              <label style={{ color: "var(--fp-text-secondary)" }}>Random seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 42)}
                className="mt-1 h-9 w-full rounded-[10px] px-2.5 tabular-nums outline-none"
                style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
              />
            </div>
          )}

          <div>
            <label style={{ color: "var(--fp-text-secondary)" }}>Color by</label>
            <select
              value={colorBy}
              onChange={(e) => setColorBy(e.target.value as "participant_code" | "session_code")}
              className="mt-1 h-9 w-full rounded-[10px] px-2.5 outline-none"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              <option value="participant_code">Participant</option>
              <option value="session_code">Session</option>
            </select>
          </div>
        </div>

        {drResult?.status === "ok" ? (
          <>
            <div className="flex flex-wrap gap-4 text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
              <span>Dims: <strong style={{ color: "var(--fp-text)" }}>{drResult.input_dims} → {drResult.output_dims}</strong></span>
              <span>Runtime: <strong style={{ color: "var(--fp-text)" }}>{drResult.runtime_ms} ms</strong></span>
              {drResult.explained_variance_sum !== null && drResult.explained_variance_sum !== undefined && (
                <span>Explained variance: <strong style={{ color: "var(--fp-text)" }}>{(drResult.explained_variance_sum * 100).toFixed(2)}%</strong></span>
              )}
              {drResult.squared_energy_ratio !== null && drResult.squared_energy_ratio !== undefined && (
                <span>Squared singular energy: <strong style={{ color: "var(--fp-text)" }}>{(drResult.squared_energy_ratio * 100).toFixed(2)}%</strong></span>
              )}
              {drResult.reconstruction_error !== null && drResult.reconstruction_error !== undefined && (
                <span>Reconstruction error (Frobenius): <strong style={{ color: "var(--fp-text)" }}>{drResult.reconstruction_error}</strong></span>
              )}
              {drResult.components_for_90 && (
                <span>90% / 95% var comps: <strong style={{ color: "var(--fp-text)" }}>{drResult.components_for_90} / {drResult.components_for_95 ?? "—"}</strong></span>
              )}
            </div>

            {drResult.notice && (
              <p className="text-[12px]" style={{ color: "#B45309" }}>
                {drResult.notice}
              </p>
            )}

            <div className="grid gap-4 lg:grid-cols-12">
              <div className={drResult.algorithm === "pca" || drResult.algorithm === "svd" ? "lg:col-span-7" : "lg:col-span-12"}>
                <PlotlyChart
                  height={330}
                  data={groupKeys.map((g) => {
                    const sub = points.filter((p) => p[colorBy] === g);
                    if (has3D && nComponents >= 3) {
                      return {
                        type: "scatter3d",
                        mode: "markers",
                        name: g,
                        x: sub.map((p) => p.x),
                        y: sub.map((p) => p.y),
                        z: sub.map((p) => p.z),
                        marker: { size: 4, opacity: 0.85 },
                      };
                    }
                    return {
                      type: "scatter",
                      mode: "markers",
                      name: g,
                      x: sub.map((p) => p.x),
                      y: sub.map((p) => p.y ?? 0),
                      marker: { size: 7, opacity: 0.85 },
                    };
                  })}
                  layout={{
                    xaxis: { title: `${drResult.algorithm.toUpperCase()} 1` },
                    yaxis: { title: `${drResult.algorithm.toUpperCase()} 2` },
                  }}
                />
              </div>

              {drResult.algorithm === "pca" && drResult.explained_variance_ratios && (
                <div className="lg:col-span-5">
                  <PlotlyChart
                    height={330}
                    data={[
                      {
                        type: "bar",
                        name: "Individual",
                        x: drResult.explained_variance_ratios.map((_, i) => `PC${i + 1}`),
                        y: drResult.explained_variance_ratios.map((v) => v * 100),
                        marker: { color: "#2859D9" },
                      },
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        name: "Cumulative %",
                        x: drResult.explained_variance_ratios.map((_, i) => `PC${i + 1}`),
                        y: (drResult.cumulative_explained_variance ?? []).map((v) => v * 100),
                        line: { color: "#18765B", width: 2 },
                      },
                    ]}
                    layout={{ title: "PCA Scree Plot", yaxis: { title: "Variance (%)" } }}
                  />
                </div>
              )}

              {drResult.algorithm === "svd" && drResult.full_spectrum && (
                <div className="lg:col-span-5">
                  <PlotlyChart
                    height={330}
                    data={[
                      {
                        type: "scatter",
                        mode: "lines+markers",
                        x: drResult.full_spectrum.map((_, i) => i + 1),
                        y: drResult.full_spectrum,
                        line: { color: "#2859D9", width: 2 },
                      },
                    ]}
                    layout={{
                      title: "Singular-Value Spectrum",
                      xaxis: { title: "Component index" },
                      yaxis: { title: "σ" },
                    }}
                  />
                </div>
              )}
            </div>
          </>
        ) : drResult ? (
          <p className="text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
            {drResult.reason ?? "Could not compute projection."}
          </p>
        ) : null}
      </section>

      {/* 4. Algorithm Comparison & Pipeline Config */}
      <div className="grid gap-5 lg:grid-cols-12">
        <section
          className="space-y-3 rounded-[18px] p-5 lg:col-span-8"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Side-by-side algorithm comparison
            </h2>
            <button
              type="button"
              disabled={cmpBusy}
              onClick={() => void runComparison()}
              className="h-8 rounded-[9px] px-3 text-[12px] font-medium disabled:opacity-45"
              style={{ backgroundColor: "var(--fp-selected-bg)", color: "var(--fp-accent)" }}
            >
              {cmpBusy ? "Comparing..." : "Compare PCA, LDA, SVD & t-SNE"}
            </button>
          </div>
          {cmpRows.length > 0 && (
            <div className="overflow-x-auto text-[12px]">
              <table className="w-full text-left">
                <thead>
                  <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                    <th className="py-2 pr-3 font-medium">Method</th>
                    <th className="py-2 pr-3 font-medium">Type</th>
                    <th className="py-2 pr-3 font-medium">Dims</th>
                    <th className="py-2 pr-3 font-medium">Runtime</th>
                    <th className="py-2 pr-3 font-medium">Variance / Energy</th>
                    <th className="py-2 font-medium">Recon. error</th>
                  </tr>
                </thead>
                <tbody>
                  {cmpRows.map((r) => (
                    <tr key={String(r.algorithm)} style={{ borderBottom: "1px solid var(--fp-divider)" }}>
                      <td className="py-2 pr-3 font-semibold">{String(r.algorithm)}</td>
                      <td className="py-2 pr-3">{r.supervised ? "Supervised" : "Unsupervised"}</td>
                      <td className="py-2 pr-3 tabular-nums">{String(r.input_dims ?? "—")} → {String(r.output_dims ?? "—")}</td>
                      <td className="py-2 pr-3 tabular-nums">{String(r.runtime_ms ?? "—")} ms</td>
                      <td className="py-2 pr-3 tabular-nums">
                        {typeof r.explained_variance_or_energy === "number"
                          ? `${(r.explained_variance_or_energy * 100).toFixed(2)}%`
                          : "N/A"}
                      </td>
                      <td className="py-2 tabular-nums">{String(r.reconstruction_error ?? "N/A")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section
          className="space-y-3 rounded-[18px] p-5 lg:col-span-4"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Phase 6.4 pipeline config
          </h2>
          <p className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Saves your preferred settings for upcoming session-aware model training.
          </p>
          <div className="space-y-2 text-[12px]">
            <div className="flex justify-between">
              <span style={{ color: "var(--fp-text-secondary)" }}>Selection</span>
              <span className="font-medium">{selMethod}</span>
            </div>
            <div className="flex justify-between">
              <span style={{ color: "var(--fp-text-secondary)" }}>Reduction</span>
              <span className="font-medium">{algo.toUpperCase()} ({nComponents}D)</span>
            </div>
            <div className="flex justify-between">
              <span style={{ color: "var(--fp-text-secondary)" }}>Seed</span>
              <span className="font-medium tabular-nums">{seed}</span>
            </div>
          </div>
          <div className="flex gap-2 pt-1">
            <button
              type="button"
              onClick={() => void handleSaveConfig()}
              className="h-9 flex-1 rounded-[10px] text-[12px] font-medium"
              style={{ backgroundColor: "var(--fp-accent)", color: "var(--fp-accent-text)" }}
            >
              Save config
            </button>
            <button
              type="button"
              onClick={handleResetConfig}
              className="h-9 rounded-[10px] px-3 text-[12px] font-medium"
              style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
            >
              Reset
            </button>
          </div>
          {savedNotice && (
            <p className="text-[12px]" style={{ color: "var(--fp-success)" }}>
              {savedNotice}
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
