import { useEffect, useMemo, useState } from "react";
import { PlotlyChart } from "@/components/PlotlyChart";
import { getResearchVerification } from "@/services/api";

interface HistogramData {
  centers?: number[];
  counts?: number[];
}

interface TradeoffPoint {
  threshold: number;
  far: number;
  frr: number;
  tar: number;
}

interface VerificationPayload {
  status: string;
  reason?: string;
  evaluation_mode?: string;
  evaluation_mode_label?: string;
  genuine_pair_count?: number;
  impostor_pair_count?: number;
  roc_auc?: number;
  eer?: number;
  candidate_eer_threshold?: number;
  current_live_threshold?: number;
  genuine_stats?: { mean: number; std: number; histogram: HistogramData };
  impostor_stats?: { mean: number; std: number; histogram: HistogramData };
  roc_curve?: Array<{ fpr: number; tpr: number }>;
  threshold_tradeoff?: TradeoffPoint[];
  note?: string;
}

function interpolateThreshold(curve: TradeoffPoint[], thr: number): { far: number; frr: number; tar: number } {
  if (curve.length === 0) return { far: 0, frr: 0, tar: 1 };
  const sorted = [...curve].sort((a, b) => a.threshold - b.threshold);
  if (thr <= sorted[0].threshold) return sorted[0];
  if (thr >= sorted[sorted.length - 1].threshold) return sorted[sorted.length - 1];
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i];
    const b = sorted[i + 1];
    if (thr >= a.threshold && thr <= b.threshold) {
      const t = (thr - a.threshold) / Math.max(1e-9, b.threshold - a.threshold);
      const far = a.far + t * (b.far - a.far);
      const frr = a.frr + t * (b.frr - a.frr);
      return { far, frr, tar: 1 - frr };
    }
  }
  return sorted[0];
}

export function VerificationTab() {
  const [data, setData] = useState<VerificationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [threshold, setThreshold] = useState(0.4);

  useEffect(() => {
    void getResearchVerification()
      .then((res) => {
        const p = res as unknown as VerificationPayload;
        setData(p);
        if (typeof p.current_live_threshold === "number") {
          setThreshold(p.current_live_threshold);
        }
      })
      .finally(() => setLoading(false));
  }, []);

  const tradeoff = useMemo(() => data?.threshold_tradeoff ?? [], [data]);
  const liveMetrics = useMemo(() => interpolateThreshold(tradeoff, threshold), [tradeoff, threshold]);

  if (loading) {
    return (
      <div className="py-10 text-center text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
        Computing verification distributions and ROC curves...
      </div>
    );
  }

  if (!data || data.status !== "ok") {
    return (
      <div
        className="rounded-[20px] p-10 text-center"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <h3 className="text-[17px] font-semibold" style={{ color: "var(--fp-text)" }}>
          Verification evaluation unavailable
        </h3>
        <p className="mx-auto mt-2 max-w-md text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
          {data?.reason ?? "At least 2 participants with 2 independent sessions each are required."}
        </p>
      </div>
    );
  }

  const genHist = data.genuine_stats?.histogram;
  const impHist = data.impostor_stats?.histogram;
  const roc = data.roc_curve ?? [];

  return (
    <div className="space-y-6">
      {/* Header summary */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-[16px] px-4 py-3 text-[13px]"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div>
          <strong style={{ color: "var(--fp-text)" }}>{data.evaluation_mode_label ?? "Verification evaluation"}</strong>
          <span className="ml-2" style={{ color: "var(--fp-text-secondary)" }}>
            ({data.genuine_pair_count} genuine · {data.impostor_pair_count} impostor pairs)
          </span>
        </div>
        <div className="tabular-nums text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
          ROC-AUC: <strong style={{ color: "var(--fp-text)" }}>{data.roc_auc}</strong>
          {" · "}EER: <strong style={{ color: "var(--fp-text)" }}>{((data.eer ?? 0) * 100).toFixed(2)}%</strong>
          {" · "}Live threshold: <strong style={{ color: "var(--fp-accent)" }}>{data.current_live_threshold}</strong> (unchanged)
        </div>
      </div>

      {/* Distributions + ROC Curve */}
      <div className="grid gap-5 lg:grid-cols-2">
        <section
          className="rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Genuine vs impostor score distributions
          </h3>
          <PlotlyChart
            height={280}
            showToolbar
            exportName="faceprint-genuine-impostor"
            data={[
              {
                type: "bar",
                name: "Genuine pairs",
                x: genHist?.centers ?? [],
                y: genHist?.counts ?? [],
                marker: { color: "rgba(24, 118, 91, 0.72)" },
              },
              {
                type: "bar",
                name: "Impostor pairs",
                x: impHist?.centers ?? [],
                y: impHist?.counts ?? [],
                marker: { color: "rgba(199, 54, 54, 0.65)" },
              },
            ]}
            layout={{
              barmode: "overlay",
              xaxis: { title: "Cosine similarity" },
              yaxis: { title: "Pair count" },
              shapes: [
                {
                  type: "line",
                  x0: threshold,
                  x1: threshold,
                  y0: 0,
                  y1: 1,
                  yref: "paper",
                  line: { color: "#2859D9", width: 2, dash: "dash" },
                },
              ],
            }}
          />
        </section>

        <section
          className="rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
            ROC curve (AUC = {data.roc_auc})
          </h3>
          <PlotlyChart
            height={280}
            showToolbar
            exportName="faceprint-roc-curve"
            data={[
              {
                type: "scatter",
                mode: "lines",
                name: "ROC",
                x: roc.map((p) => p.fpr),
                y: roc.map((p) => p.tpr),
                line: { color: "#2859D9", width: 2.5 },
              },
              {
                type: "scatter",
                mode: "lines",
                name: "Random chance",
                x: [0, 1],
                y: [0, 1],
                line: { color: "#8B98A8", width: 1.5, dash: "dot" },
              },
            ]}
            layout={{
              xaxis: { title: "False Acceptance Rate (FAR)", range: [0, 1] },
              yaxis: { title: "True Acceptance Rate (TAR)", range: [0, 1] },
            }}
          />
        </section>
      </div>

      {/* Interactive FAR / FRR Threshold Explorer */}
      <section
        className="space-y-4 rounded-[18px] p-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Interactive threshold explorer (experimental only)
            </h3>
            <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Adjust the candidate threshold to inspect FAR, FRR, and TAR trade-offs. Does not alter live recognition.
            </p>
          </div>
          <div className="flex items-center gap-4 text-[13px] tabular-nums">
            <span>FAR: <strong style={{ color: "var(--fp-error)" }}>{(liveMetrics.far * 100).toFixed(2)}%</strong></span>
            <span>FRR: <strong style={{ color: "#D97706" }}>{(liveMetrics.frr * 100).toFixed(2)}%</strong></span>
            <span>TAR: <strong style={{ color: "var(--fp-success)" }}>{(liveMetrics.tar * 100).toFixed(2)}%</strong></span>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <span className="text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>0.00</span>
          <input
            type="range"
            min={0}
            max={0.9}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            aria-label="Experimental verification threshold"
            className="flex-1 accent-[#2859D9]"
          />
          <span className="w-12 text-right text-[13px] font-semibold tabular-nums" style={{ color: "var(--fp-accent)" }}>
            {threshold.toFixed(2)}
          </span>
        </div>

        <PlotlyChart
          height={250}
          showToolbar
          exportName="faceprint-far-frr"
          data={[
            {
              type: "scatter",
              mode: "lines+markers",
              name: "FAR",
              x: tradeoff.map((t) => t.threshold),
              y: tradeoff.map((t) => t.far * 100),
              line: { color: "#C73636", width: 2 },
            },
            {
              type: "scatter",
              mode: "lines+markers",
              name: "FRR",
              x: tradeoff.map((t) => t.threshold),
              y: tradeoff.map((t) => t.frr * 100),
              line: { color: "#D97706", width: 2 },
            },
          ]}
          layout={{
            xaxis: { title: "Cosine similarity threshold" },
            yaxis: { title: "Error rate (%)" },
            shapes: [
              {
                type: "line",
                x0: threshold,
                x1: threshold,
                y0: 0,
                y1: 1,
                yref: "paper",
                line: { color: "#2859D9", width: 2, dash: "dash" },
              },
            ],
          }}
        />

        <p className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
          {data.note}
        </p>
      </section>
    </div>
  );
}
