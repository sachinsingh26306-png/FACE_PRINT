import { useCallback, useEffect, useState } from "react";
import { PlotlyChart } from "@/components/PlotlyChart";
import { getEdaExploration, getEdaVisuals } from "@/services/api";

type ChartKind = "histogram" | "box" | "bar" | "scatter" | "density" | "violin" | "heatmap" | "spearman" | "clustered" | "facet";

interface EdaStats {
  count: number;
  missing: number;
  mean: number | null;
  median: number | null;
  mode: number | null;
  variance: number | null;
  std: number | null;
  q25: number | null;
  q75: number | null;
  iqr: number | null;
  min: number | null;
  max: number | null;
  skewness: number | null;
}

interface EdaPayload {
  status: string;
  row_count: number;
  x_feature: string;
  y_feature: string | null;
  group_by: string;
  x_is_numeric: boolean;
  y_is_numeric: boolean;
  x_stats: EdaStats | null;
  y_stats: EdaStats | null;
  pearson: { r: number | null; p_value: number | null; n: number } | null;
  spearman: { r: number | null; p_value: number | null; n: number } | null;
  density: { x: number[]; y: number[] };
  groups: Array<{
    group: string;
    count: number;
    x: Array<number | string | null>;
    y?: Array<number | null>;
    scatter_x?: Array<number | null>;
    scatter_y?: Array<number | null>;
  }>;
  heatmap: { labels: string[]; z: Array<Array<number | null>> };
  numeric_features: string[];
  categorical_features: string[];
}

export function EdaTab() {
  const [chart, setChart] = useState<ChartKind>("scatter");
  const [xFeature, setXFeature] = useState("brightness");
  const [yFeature, setYFeature] = useState("quality_score");
  const [groupBy, setGroupBy] = useState("participant_code");
  const [minQuality, setMinQuality] = useState("");
  const [data, setData] = useState<EdaPayload | null>(null);
  const [visuals, setVisuals] = useState<Record<string, unknown> | null>(null);

  const load = useCallback(async () => {
    const mq = minQuality.trim() === "" ? null : Number(minQuality);
    const [res, vis] = await Promise.all([
      getEdaExploration({
        xFeature,
        yFeature,
        groupBy,
        minQuality: mq !== null && Number.isFinite(mq) ? mq : null,
      }),
      getEdaVisuals(),
    ]);
    setData(res as unknown as EdaPayload);
    setVisuals(vis);
  }, [xFeature, yFeature, groupBy, minQuality]);

  useEffect(() => {
    void load();
  }, [load]);

  if (data?.status === "empty") {
    return (
      <div
        className="rounded-[20px] p-10 text-center"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <p className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
          No valid samples available for exploratory analysis.
        </p>
      </div>
    );
  }

  const numFeatures = data?.numeric_features ?? ["brightness", "contrast", "sharpness", "quality_score", "yaw", "pitch", "roll"];

  const traces: Record<string, unknown>[] = (() => {
    if (!data) return [];
    if (chart === "heatmap") {
      return [
        {
          type: "heatmap",
          x: data.heatmap.labels,
          y: data.heatmap.labels,
          z: data.heatmap.z,
          zmin: -1,
          zmax: 1,
          colorscale: "RdBu",
          reversescale: true,
        },
      ];
    }
    if (chart === "spearman") {
      const sh = (visuals?.spearman_heatmap as { labels: string[]; z: Array<Array<number | null>> } | undefined) ?? data.heatmap;
      return [
        {
          type: "heatmap",
          x: sh.labels,
          y: sh.labels,
          z: sh.z,
          zmin: -1,
          zmax: 1,
          colorscale: "RdBu",
          reversescale: true,
        },
      ];
    }
    if (chart === "clustered") {
      const hh = visuals?.hierarchical_heatmap as { ordered_labels: string[]; ordered_z: number[][] } | undefined;
      return hh
        ? [
            {
              type: "heatmap",
              x: hh.ordered_labels,
              y: hh.ordered_labels,
              z: hh.ordered_z,
              zmin: -1,
              zmax: 1,
              colorscale: "RdBu",
              reversescale: true,
            },
          ]
        : [];
    }
    if (chart === "facet") {
      const recs = (visuals?.facet_records as Array<Record<string, unknown>> | undefined) ?? [];
      const uniqueGroups = Array.from(new Set(recs.map((r) => String(r[groupBy] ?? "")))).slice(0, 6);
      return uniqueGroups.map((g, idx) => {
        const sub = recs.filter((r) => String(r[groupBy] ?? "") === g);
        const ax = idx === 0 ? "" : String(idx + 1);
        return {
          type: "scatter",
          mode: "markers",
          name: g,
          x: sub.map((r) => r[xFeature]),
          y: sub.map((r) => r[yFeature]),
          xaxis: `x${ax}`,
          yaxis: `y${ax}`,
          marker: { size: 6, opacity: 0.78 },
        };
      });
    }
    if (chart === "bar") {
      return [
        {
          type: "bar",
          x: data.groups.map((g) => g.group),
          y: data.groups.map((g) => g.count),
          marker: { color: "#2859D9" },
        },
      ];
    }
    if (chart === "density") {
      return [
        {
          type: "scatter",
          mode: "lines",
          fill: "tozeroy",
          x: data.density.x,
          y: data.density.y,
          line: { color: "#2859D9", width: 2 },
        },
      ];
    }
    if (chart === "histogram") {
      return data.groups.map((g) => ({
        type: "histogram",
        name: g.group,
        x: g.x,
        opacity: 0.72,
      }));
    }
    if (chart === "box") {
      return data.groups.map((g) => ({
        type: "box",
        name: g.group,
        y: g.x,
      }));
    }
    if (chart === "violin") {
      return data.groups.map((g) => ({
        type: "violin",
        name: g.group,
        y: g.x,
        box: { visible: true },
        meanline: { visible: true },
      }));
    }
    return data.groups.map((g) => ({
      type: "scatter",
      mode: "markers",
      name: g.group,
      x: g.scatter_x ?? [],
      y: g.scatter_y ?? [],
      marker: { size: 7, opacity: 0.8 },
    }));
  })();

  const stats = data?.x_stats;

  return (
    <div className="space-y-5">
      {/* Controls */}
      <div
        className="grid gap-3 rounded-[16px] p-4 sm:grid-cols-2 lg:grid-cols-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div>
          <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Chart type
          </label>
          <select
            value={chart}
            onChange={(e) => setChart(e.target.value as ChartKind)}
            className="mt-1 h-9 w-full rounded-[10px] px-2.5 text-[13px] outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            <option value="scatter">Scatter plot</option>
            <option value="histogram">Histogram</option>
            <option value="box">Box plot</option>
            <option value="violin">Violin plot</option>
            <option value="density">Density (KDE)</option>
            <option value="bar">Bar chart (group counts)</option>
            <option value="heatmap">Pearson correlation heatmap</option>
            <option value="spearman">Spearman correlation heatmap</option>
            <option value="clustered">Hierarchical clustered heatmap</option>
            <option value="facet">Facet grid (subplots)</option>
          </select>
        </div>

        <div>
          <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            X / primary feature
          </label>
          <select
            value={xFeature}
            onChange={(e) => setXFeature(e.target.value)}
            className="mt-1 h-9 w-full rounded-[10px] px-2.5 text-[13px] outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            {numFeatures.map((f) => (
              <option key={f} value={f}>
                {f.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Y feature (scatter)
          </label>
          <select
            value={yFeature}
            onChange={(e) => setYFeature(e.target.value)}
            className="mt-1 h-9 w-full rounded-[10px] px-2.5 text-[13px] outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            {numFeatures.map((f) => (
              <option key={f} value={f}>
                {f.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Group by
          </label>
          <select
            value={groupBy}
            onChange={(e) => setGroupBy(e.target.value)}
            className="mt-1 h-9 w-full rounded-[10px] px-2.5 text-[13px] outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            <option value="participant_code">Participant</option>
            <option value="session_code">Session</option>
            <option value="pose_category">Head pose</option>
          </select>
        </div>

        <div>
          <label className="text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            Min quality filter
          </label>
          <input
            type="number"
            min={0}
            max={1}
            step={0.05}
            placeholder="None"
            value={minQuality}
            onChange={(e) => setMinQuality(e.target.value)}
            className="mt-1 h-9 w-full rounded-[10px] px-2.5 text-[13px] outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          />
        </div>
      </div>

      {/* Main Chart */}
      <section
        className="rounded-[18px] p-5"
        style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[13px]">
          <span className="font-semibold" style={{ color: "var(--fp-text)" }}>
            {chart === "heatmap"
              ? "Pearson correlation matrix"
              : chart === "spearman"
                ? "Spearman rank correlation matrix"
                : chart === "clustered"
                  ? "Hierarchically clustered correlation heatmap (average linkage)"
                  : chart === "facet"
                    ? `Facet grid by ${groupBy.replace(/_/g, " ")} (${xFeature} vs ${yFeature})`
                    : `${xFeature.replace(/_/g, " ")}${chart === "scatter" ? ` vs ${yFeature.replace(/_/g, " ")}` : ""}`}
          </span>
          {chart === "scatter" && data?.pearson && data?.spearman && (
            <span className="tabular-nums text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
              Pearson r = {data.pearson.r ?? "—"} · Spearman ρ = {data.spearman.r ?? "—"} (n={data.pearson.n})
            </span>
          )}
        </div>
        <PlotlyChart
          height={360}
          showToolbar
          exportName={`faceprint-eda-${chart}`}
          data={traces}
          layout={
            chart === "facet"
              ? {
                  grid: { rows: 2, columns: 3, pattern: "independent" },
                  showlegend: true,
                }
              : {
                  barmode: chart === "histogram" ? "overlay" : undefined,
                  xaxis: { title: chart === "bar" ? groupBy : ["heatmap", "spearman", "clustered"].includes(chart) ? undefined : xFeature },
                  yaxis: {
                    title:
                      chart === "bar"
                        ? "Sample count"
                        : chart === "density"
                          ? "Density"
                          : chart === "scatter"
                            ? yFeature
                            : ["heatmap", "spearman", "clustered"].includes(chart)
                              ? undefined
                              : xFeature,
                  },
                }
          }
        />
        <p className="mt-2 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
          Consecutive webcam frames within a session are correlated, not independent participants. Treat correlations as descriptive summaries rather than strong inferential proof.
        </p>
      </section>

      {/* Complete Descriptive Statistics */}
      {stats && (
        <section
          className="rounded-[16px] p-5"
          style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
        >
          <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Summary statistics · {xFeature.replace(/_/g, " ")} ({data?.row_count ?? 0} filtered samples)
          </h3>
          <div className="mt-3 grid grid-cols-3 gap-3 text-[13px] sm:grid-cols-4 lg:grid-cols-6">
            {[
              ["Count", stats.count],
              ["Missing", stats.missing],
              ["Mean", stats.mean],
              ["Median", stats.median],
              ["Mode", stats.mode],
              ["Variance", stats.variance],
              ["Std dev", stats.std],
              ["Q25", stats.q25],
              ["Q75", stats.q75],
              ["IQR", stats.iqr],
              ["Min / Max", stats.min !== null && stats.max !== null ? `${stats.min} / ${stats.max}` : "—"],
              ["Skewness", stats.skewness],
            ].map(([label, val]) => (
              <div
                key={String(label)}
                className="rounded-[10px] px-3 py-2"
                style={{ backgroundColor: "var(--fp-bg)" }}
              >
                <div className="text-[11px]" style={{ color: "var(--fp-text-secondary)" }}>
                  {label}
                </div>
                <div className="mt-0.5 font-semibold tabular-nums" style={{ color: "var(--fp-text)" }}>
                  {val === null || val === undefined ? "Undefined" : String(val)}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
