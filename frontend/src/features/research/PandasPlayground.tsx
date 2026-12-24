import { useCallback, useEffect, useState } from "react";
import { runPandasDemo } from "@/services/api";

interface PandasResult {
  status: string;
  operation: string;
  description: string;
  columns: string[];
  rows: Array<Record<string, string | number | null>>;
}

const OPERATIONS = [
  { id: "groupby_agg", label: "Groupby & aggregate" },
  { id: "pivot_table", label: "Pivot table" },
  { id: "melt_table", label: "Melt (wide → long)" },
  { id: "merge_metadata", label: "Merge participant summary" },
  { id: "rank_samples", label: "Rank samples" },
  { id: "filter_rows", label: "Filter rows" },
  { id: "sort_rows", label: "Sort rows" },
  { id: "select_columns", label: "Select columns" },
] as const;

export function PandasPlayground() {
  const [operation, setOperation] = useState<string>("groupby_agg");
  const [groupBy, setGroupBy] = useState("participant_code");
  const [valueCol, setValueCol] = useState("quality_score");
  const [result, setResult] = useState<PandasResult | null>(null);

  const execute = useCallback(async () => {
    const res = (await runPandasDemo({
      operation,
      group_by: groupBy,
      value_col: valueCol,
    })) as unknown as PandasResult;
    setResult(res);
  }, [operation, groupBy, valueCol]);

  useEffect(() => {
    void execute();
  }, [execute]);

  return (
    <section
      className="space-y-4 rounded-[18px] p-5"
      style={{ backgroundColor: "var(--fp-surface)", border: "1px solid var(--fp-divider)" }}
    >
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-[15px] font-semibold" style={{ color: "var(--fp-text)" }}>
            Pandas data manipulation
          </h2>
          <p className="mt-0.5 text-[12px]" style={{ color: "var(--fp-text-secondary)" }}>
            {result?.description ?? "Explore real Pandas operations on the experimental metadata DataFrame."}
          </p>
        </div>

        <div className="flex flex-wrap gap-2 text-[12px]">
          <select
            value={operation}
            onChange={(e) => setOperation(e.target.value)}
            aria-label="Pandas operation"
            className="h-9 rounded-[10px] px-2.5 outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            {OPERATIONS.map((op) => (
              <option key={op.id} value={op.id}>
                {op.label}
              </option>
            ))}
          </select>

          <select
            value={groupBy}
            onChange={(e) => setGroupBy(e.target.value)}
            aria-label="Group key"
            className="h-9 rounded-[10px] px-2.5 outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            <option value="participant_code">Group: Participant</option>
            <option value="session_code">Group: Session</option>
            <option value="pose_category">Group: Head pose</option>
          </select>

          <select
            value={valueCol}
            onChange={(e) => setValueCol(e.target.value)}
            aria-label="Metric column"
            className="h-9 rounded-[10px] px-2.5 outline-none"
            style={{ backgroundColor: "var(--fp-bg)", border: "1px solid var(--fp-divider)" }}
          >
            <option value="quality_score">Metric: Quality</option>
            <option value="brightness">Metric: Brightness</option>
            <option value="contrast">Metric: Contrast</option>
            <option value="sharpness">Metric: Sharpness</option>
            <option value="yaw">Metric: Yaw</option>
            <option value="pitch">Metric: Pitch</option>
          </select>
        </div>
      </div>

      {result?.status === "ok" && result.columns.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[12px]">
            <thead>
              <tr style={{ color: "var(--fp-text-secondary)", borderBottom: "1px solid var(--fp-divider)" }}>
                {result.columns.map((c) => (
                  <th key={c} className="whitespace-nowrap px-3 py-2 font-medium">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.rows.map((r, i) => (
                <tr key={i} style={{ borderBottom: "1px solid var(--fp-divider)" }}>
                  {result.columns.map((c) => (
                    <td key={c} className="whitespace-nowrap px-3 py-1.5 tabular-nums">
                      {r[c] === null || r[c] === undefined ? "—" : String(r[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
