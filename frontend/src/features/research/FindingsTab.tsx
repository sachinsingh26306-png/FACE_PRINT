import { useEffect, useState } from "react";
import { PlotlyChart } from "@/components/PlotlyChart";
import { getResearchFindings } from "@/services/api";

interface FindingItem {
  id: string;
  category: string;
  headline: string;
  measurement: string;
  interpretation: string;
  chart_ref: string;
}

interface FindingsPayload {
  status: string;
  findings: FindingItem[];
  limitations: string[];
  future_improvements: string[];
  supporting_data?: {
    dr_comparison?: Array<{ algorithm: string; explained_variance_or_energy: number | null; runtime_ms: number | null }>;
    classification_models?: Array<{ algorithm: string; train_accuracy: number; test_accuracy: number; macro_f1: number }>;
    regression_models?: Array<{ algorithm: string; mae: number; rmse: number; r2: number }>;
    lighting_points?: Array<{ brightness: number; similarity: number; participant_code: string }>;
    lighting_trend?: { x: number[]; y: number[] } | null;
    pose_stats?: Array<{ pose: string; mean: number; median: number; values: number[] }>;
  };
}

export function FindingsTab() {
  const [data, setData] = useState<FindingsPayload | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    void getResearchFindings()
      .then((res) => setData(res as unknown as FindingsPayload))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="py-10 text-center text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
        Synthesizing deterministic findings from real experimental results...
      </div>
    );
  }

  if (!data || data.status === "empty") {
    return (
      <div
        className="rounded-[20px] p-10 text-center"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <p className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
          No experimental data available to generate research findings.
        </p>
      </div>
    );
  }

  const sd = data.supporting_data ?? {};
  const cls = sd.classification_models ?? [];
  const reg = sd.regression_models ?? [];
  const light = sd.lighting_points ?? [];
  const poses = sd.pose_stats ?? [];

  return (
    <div className="space-y-6">
      {/* Deterministic Conclusions Grid */}
      <div className="grid gap-4 md:grid-cols-2">
        {data.findings.map((f) => (
          <article
            key={f.id}
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <div className="text-[11px] font-semibold uppercase tracking-[0.06em]" style={{ color: "var(--fp-accent)" }}>
              {f.category}
            </div>
            <h3 className="mt-1 text-[16px] font-semibold leading-snug" style={{ color: "var(--fp-text)" }}>
              {f.headline}
            </h3>
            <p className="mt-2 text-[12px]" style={{ color: "var(--fp-text)" }}>
              <strong>Measured:</strong> {f.measurement}
            </p>
            <p className="mt-1.5 text-[12px] leading-relaxed" style={{ color: "var(--fp-text-secondary)" }}>
              <strong>Interpretation:</strong> {f.interpretation}
            </p>
          </article>
        ))}
      </div>

      {/* Supporting Charts Paired with Findings */}
      <div className="grid gap-5 lg:grid-cols-2">
        {cls.length > 0 && (
          <section
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h3 className="text-[14px] font-semibold">Classification: Train vs held-out accuracy</h3>
            <PlotlyChart
              height={250}
              showToolbar
              exportName="findings-classification"
              data={[
                {
                  type: "bar",
                  name: "Train accuracy",
                  x: cls.map((m) => m.algorithm),
                  y: cls.map((m) => m.train_accuracy),
                  marker: { color: "#8B98A8" },
                },
                {
                  type: "bar",
                  name: "Held-out accuracy",
                  x: cls.map((m) => m.algorithm),
                  y: cls.map((m) => m.test_accuracy),
                  marker: { color: "#2859D9" },
                },
              ]}
              layout={{ barmode: "group", yaxis: { title: "Accuracy", range: [0, 1.08] } }}
            />
          </section>
        )}

        {reg.length > 0 && (
          <section
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h3 className="text-[14px] font-semibold">Regression R² (zero baseline shown)</h3>
            <PlotlyChart
              height={250}
              showToolbar
              exportName="findings-regression-r2"
              data={[
                {
                  type: "bar",
                  x: reg.map((m) => m.algorithm),
                  y: reg.map((m) => m.r2),
                  marker: { color: reg.map((m) => (m.r2 < 0 ? "#C73636" : "#18765B")) },
                },
              ]}
              layout={{
                yaxis: { title: "R² score", zeroline: true, zerolinewidth: 2, zerolinecolor: "#626873" },
              }}
            />
          </section>
        )}

        {light.length > 0 && (
          <section
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h3 className="text-[14px] font-semibold">Lighting vs cross-session similarity</h3>
            <PlotlyChart
              height={250}
              showToolbar
              exportName="findings-lighting"
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  name: "Samples",
                  x: light.map((p) => p.brightness),
                  y: light.map((p) => p.similarity),
                  marker: { size: 6, color: "#2859D9", opacity: 0.72 },
                },
                ...(sd.lighting_trend
                  ? [
                      {
                        type: "scatter",
                        mode: "lines",
                        name: "Descriptive trend",
                        x: sd.lighting_trend.x,
                        y: sd.lighting_trend.y,
                        line: { color: "#D97706", width: 2, dash: "dash" },
                      },
                    ]
                  : []),
              ]}
              layout={{ xaxis: { title: "Brightness" }, yaxis: { title: "Cosine similarity" } }}
            />
          </section>
        )}

        {poses.length > 0 && (
          <section
            className="rounded-[18px] p-5"
            style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
          >
            <h3 className="text-[14px] font-semibold">Head pose similarity distribution</h3>
            <PlotlyChart
              height={250}
              showToolbar
              exportName="findings-pose"
              data={poses.map((p) => ({
                type: "box",
                name: p.pose,
                y: p.values,
              }))}
              layout={{ xaxis: { title: "Head pose" }, yaxis: { title: "Cosine similarity" } }}
            />
          </section>
        )}
      </div>

      {/* Limitations & Future Work */}
      <div className="grid gap-5 lg:grid-cols-2">
        <section
          className="rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Experimental limitations
          </h3>
          <ul className="mt-2.5 space-y-1.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
            {data.limitations.map((item) => (
              <li key={item}>• {item}</li>
            ))}
          </ul>
        </section>

        <section
          className="rounded-[18px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Future improvement opportunities
          </h3>
          <ul className="mt-2.5 space-y-1.5 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
            {data.future_improvements.map((item) => (
              <li key={item}>• {item}</li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
