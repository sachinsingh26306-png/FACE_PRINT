import { useEffect, useRef } from "react";
import { useTheme } from "@/context/ThemeContext";

interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  height?: number;
  showToolbar?: boolean;
  exportName?: string;
}

type PlotlyModule = {
  newPlot: (
    root: HTMLElement,
    data: Record<string, unknown>[],
    layout: Record<string, unknown>,
    config: Record<string, unknown>,
  ) => Promise<unknown>;
  purge: (root: HTMLElement) => void;
  Plots: { resize: (root: HTMLElement) => void };
};

let plotlyPromise: Promise<PlotlyModule> | null = null;

function loadPlotly(): Promise<PlotlyModule> {
  if (!plotlyPromise) {
    plotlyPromise = import("plotly.js-dist-min").then(
      (mod) => (mod.default ?? mod) as unknown as PlotlyModule,
    );
  }
  return plotlyPromise;
}

export function PlotlyChart({
  data,
  layout = {},
  height = 280,
  showToolbar = false,
  exportName = "faceprint-chart",
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { resolved } = useTheme();
  const isDark = resolved === "dark";

  useEffect(() => {
    let active = true;
    let observer: ResizeObserver | null = null;
    const el = containerRef.current;
    if (!el) return;

    const textColor = isDark ? "#A1A7B2" : "#626873";
    const titleColor = isDark ? "#F5F6F8" : "#191B1F";
    const gridColor = isDark ? "#2B2F36" : "#ECEDF0";

    const userX = (layout.xaxis as Record<string, unknown> | undefined) ?? {};
    const userY = (layout.yaxis as Record<string, unknown> | undefined) ?? {};

    const normalizeAxisTitle = (t: unknown, standoff: number) =>
      typeof t === "string"
        ? { text: t, font: { color: textColor, size: 12 }, standoff }
        : t;

    const mergedLayout: Record<string, unknown> = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: {
        family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
        size: 12,
        color: textColor,
      },
      title: layout.title
        ? {
            ...(typeof layout.title === "string"
              ? { text: layout.title }
              : (layout.title as Record<string, unknown>)),
            font: { size: 13, color: titleColor },
          }
        : undefined,
      margin: { t: 24, r: 20, b: 48, l: 54, ...(layout.margin as Record<string, unknown> | undefined) },
      hoverlabel: {
        bgcolor: isDark ? "#22252B" : "#FFFFFF",
        bordercolor: isDark ? "#30343B" : "#E5E7EB",
        font: {
          family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
          size: 12,
          color: titleColor,
        },
      },
      xaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        tickfont: { color: textColor, size: 11 },
        automargin: true,
        ...userX,
        ...(userX.title !== undefined ? { title: normalizeAxisTitle(userX.title, 10) } : {}),
      },
      yaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        tickfont: { color: textColor, size: 11 },
        automargin: true,
        ...userY,
        ...(userY.title !== undefined ? { title: normalizeAxisTitle(userY.title, 8) } : {}),
      },
      ...Object.fromEntries(
        Object.entries(layout).filter(([k]) => !["title", "margin", "xaxis", "yaxis"].includes(k)),
      ),
    };

    void loadPlotly().then((Plotly) => {
      if (!active || !containerRef.current) return;
      void Plotly.newPlot(containerRef.current, data, mergedLayout, {
        displayModeBar: showToolbar ? "hover" : false,
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d", "sendDataToCloud"],
        toImageButtonOptions: {
          format: "png",
          filename: exportName,
          scale: 2,
        },
        responsive: true,
      });
      observer = new ResizeObserver(() => {
        if (containerRef.current) {
          Plotly.Plots.resize(containerRef.current);
        }
      });
      observer.observe(containerRef.current);
    });

    return () => {
      active = false;
      observer?.disconnect();
      if (el) {
        void loadPlotly().then((Plotly) => {
          try {
            Plotly.purge(el);
          } catch {
            // Ignore cleanup errors
          }
        });
      }
    };
  }, [data, layout, isDark, showToolbar, exportName]);

  return <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />;
}
