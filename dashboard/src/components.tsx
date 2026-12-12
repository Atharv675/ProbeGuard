import { useEffect, useRef, type ReactNode } from "react";
import * as echarts from "echarts";
import { download, toCSV, type Row } from "./api";

/** ECharts panel with PNG + CSV export (BRIEF §11: every chart exportable). */
export function Chart({
  id,
  title,
  option,
  rows,
  height = 320,
}: {
  id: string;
  title: string;
  option: echarts.EChartsOption;
  rows: Row[];
  height?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);
  useEffect(() => {
    if (!ref.current) return;
    const dark = document.documentElement.dataset.theme === "dark";
    inst.current = echarts.init(ref.current, dark ? "dark" : undefined, { renderer: "canvas" });
    const onResize = () => inst.current?.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      inst.current?.dispose();
    };
  }, []);
  useEffect(() => {
    inst.current?.setOption({ tooltip: { trigger: "item" }, ...option }, true);
  }, [option]);
  const png = () => {
    const url = inst.current?.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: "#fff" });
    if (url) {
      const a = document.createElement("a");
      a.href = url;
      a.download = `${id}.png`;
      a.click();
    }
  };
  return (
    <figure className="panel" data-testid={`chart-${id}`}>
      <figcaption>
        <span>{title}</span>
        <span className="exports">
          <button onClick={png}>PNG</button>
          <button onClick={() => download(`${id}.csv`, toCSV(rows))}>CSV</button>
        </span>
      </figcaption>
      <div ref={ref} style={{ height }} role="img" aria-label={title} />
    </figure>
  );
}

export function DataTable({
  id,
  title,
  rows,
  columns,
}: {
  id: string;
  title: string;
  rows: Row[];
  columns?: { key: string; label: string; render?: (r: Row) => ReactNode }[];
}) {
  type Col = { key: string; label: string; render?: (r: Row) => ReactNode };
  const cols: Col[] = columns ?? Object.keys(rows[0] ?? {}).map((k) => ({ key: k, label: k }));
  return (
    <figure className="panel" data-testid={`table-${id}`}>
      <figcaption>
        <span>{title}</span>
        <span className="exports">
          <button onClick={() => download(`${id}.csv`, toCSV(rows))}>CSV</button>
        </span>
      </figcaption>
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c.key}>{c.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {cols.map((c) => (
                  <td key={c.key}>{c.render ? c.render(r) : String(r[c.key] ?? "–")}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}

/** Loading / error / empty states shared by every page (BRIEF §11). */
export function State({
  q,
  empty,
  children,
}: {
  q: { isPending: boolean; isError: boolean; error?: Error | null };
  empty?: boolean;
  children: ReactNode;
}) {
  if (q.isPending) return <p role="status">Loading…</p>;
  if (q.isError)
    return (
      <p className="empty" role="status">
        Results not available ({q.error?.message ?? "error"}). Run <code>make eval-phase3</code> and
        start the API.
      </p>
    );
  if (empty)
    return (
      <p className="empty" role="status">
        No rows for this selection.
      </p>
    );
  return <>{children}</>;
}

/** Typed heatmap cell label: the third value of [x, y, v], or blank. */
export const heatLabel =
  (digits: number) =>
  (p: echarts.DefaultLabelFormatterCallbackParams): string => {
    const v = Array.isArray(p.value) ? Number(p.value[2]) : Number.NaN;
    return Number.isFinite(v) ? v.toFixed(digits) : "";
  };
