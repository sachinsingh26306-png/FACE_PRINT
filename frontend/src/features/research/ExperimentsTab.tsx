import { useEffect, useState } from "react";
import { PlotlyChart } from "@/components/PlotlyChart";
import { getResearchExperiments } from "@/services/api";

interface ExperimentsPayload {
  status: string;
  reason?: string;
  eligible_participants?: string[];
  excluded_participants?: Array<{ participant_code: string; session_count: number; reason: string }>;
  experiment_a: {
    status: string;
    reason?: string;
    sample_count?: number;
    session_count?: number;
    pearson?: { r: number | null; p_value: number | null } | null;
    spearman?: { r: number | null; p_value: number | null } | null;
    trend_line?: { slope: number; intercept: number; x: number[]; y: number[] } | null;
    points?: Array<{ brightness: number; similarity: number; participant_code: string; pose_category: string }>;
    observations?: string[];
    methodology_note?: string;
  };
  experiment_b: {
    status: string;
    reason?: string;
    sample_count?: number;
    session_count?: number;
    pose_stats?: Array<{
      pose: string;
      count: number;
      mean: number | null;
      median: number | null;
      std: number | null;
      iqr: number | null;
      values: number[];
    }>;
    observations?: string[];
    methodology_note?: string;
  };
}

export function ExperimentsTab() {
  const [data, setData] = useState<ExperimentsPayload | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    void getResearchExperiments()
      .then((res) => setData(res as unknown as ExperimentsPayload))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="py-10 text-center text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
        Computing cross-session experiments...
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
          Insufficient independent sessions
        </h3>
        <p className="mx-auto mt-2 max-w-md text-[14px]" style={{ color: "var(--fp-text-secondary)" }}>
          {data?.reason ?? "Enroll at least 2 independent sessions for a participant to run cross-session experiments."}
        </p>
      </div>
    );
  }

  const expA = data.experiment_a;
  const expB = data.experiment_b;

  const aPoints = expA.points ?? [];
  const aGroups = Array.from(new Set(aPoints.map((p) => p.participant_code)));

  return (
    <div className="space-y-6">
      {/* Eligibility Banner */}
      {data.excluded_participants && data.excluded_participants.length > 0 && (
        <div
          className="rounded-[12px] px-4 py-2.5 text-[12px]"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)", color: "var(--fp-text-secondary)" }}
        >
          Eligible participants: <strong style={{ color: "var(--fp-text)" }}>{data.eligible_participants?.join(", ")}</strong>
          {" · "}Excluded ({data.excluded_participants.map((e) => `${e.participant_code}: ${e.session_count}s`).join(", ")}) — requires ≥ 2 independent sessions.
        </div>
      )}

      {/* Experiment A: Lighting vs Cross-Session Similarity */}
      <section
        className="space-y-4 rounded-[18px] p-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-[17px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Experiment A — Lighting and facial similarity
            </h2>
            <p className="mt-1 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
              {expA.methodology_note}
            </p>
          </div>
          <div className="text-right text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
            {expA.sample_count} samples · {expA.session_count} sessions
            {expA.pearson ? ` · r=${expA.pearson.r}` : ""}
            {expA.spearman ? ` · ρ=${expA.spearman.r}` : ""}
          </div>
        </div>

        <PlotlyChart
          height={290}
          showToolbar
          exportName="experiment-a-lighting"
          data={[
            ...aGroups.map((code) => {
              const sub = aPoints.filter((p) => p.participant_code === code);
              return {
                type: "scatter",
                mode: "markers",
                name: code,
                x: sub.map((p) => p.brightness),
                y: sub.map((p) => p.similarity),
                marker: { size: 7, opacity: 0.8 },
              };
            }),
            ...(expA.trend_line
              ? [
                  {
                    type: "scatter",
                    mode: "lines",
                    name: "Descriptive trend",
                    x: expA.trend_line.x,
                    y: expA.trend_line.y,
                    line: { color: "#D97706", width: 2, dash: "dash" },
                  },
                ]
              : []),
          ]}
          layout={{
            xaxis: { title: "Brightness" },
            yaxis: { title: "Cross-session cosine similarity" },
          }}
        />

        <ul className="space-y-1 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
          {(expA.observations ?? []).map((obs) => (
            <li key={obs}>• {obs}</li>
          ))}
        </ul>
      </section>

      {/* Experiment B: Head Pose vs Cross-Session Similarity */}
      <section
        className="space-y-4 rounded-[18px] p-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-[17px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Experiment B — Head pose and facial similarity
            </h2>
            <p className="mt-1 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
              {expB.methodology_note}
            </p>
          </div>
          <div className="text-right text-[12px] tabular-nums" style={{ color: "var(--fp-text-secondary)" }}>
            {expB.sample_count} samples · {expB.session_count} sessions
          </div>
        </div>

        <PlotlyChart
          height={280}
          showToolbar
          exportName="experiment-b-pose"
          data={(expB.pose_stats ?? []).map((ps) => ({
            type: "box",
            name: ps.pose,
            y: ps.values,
          }))}
          layout={{
            xaxis: { title: "Head pose" },
            yaxis: { title: "Cross-session cosine similarity" },
          }}
        />

        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px]">
            <thead>
              <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                <th className="py-2 pr-4 font-medium">Pose</th>
                <th className="py-2 pr-4 font-medium">Count</th>
                <th className="py-2 pr-4 font-medium">Mean</th>
                <th className="py-2 pr-4 font-medium">Median</th>
                <th className="py-2 pr-4 font-medium">Std</th>
                <th className="py-2 font-medium">IQR</th>
              </tr>
            </thead>
            <tbody>
              {(expB.pose_stats ?? []).map((ps) => (
                <tr key={ps.pose} style={{ borderBottom: "1px solid var(--fp-divider)" }}>
                  <td className="py-2 pr-4 font-medium capitalize">{ps.pose}</td>
                  <td className="py-2 pr-4 tabular-nums">{ps.count}</td>
                  <td className="py-2 pr-4 tabular-nums">{ps.mean ?? "—"}</td>
                  <td className="py-2 pr-4 tabular-nums">{ps.median ?? "—"}</td>
                  <td className="py-2 pr-4 tabular-nums">{ps.std ?? "—"}</td>
                  <td className="py-2 tabular-nums">{ps.iqr ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <ul className="space-y-1 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
          {(expB.observations ?? []).map((obs) => (
            <li key={obs}>• {obs}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
