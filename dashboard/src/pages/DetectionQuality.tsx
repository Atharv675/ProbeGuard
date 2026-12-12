import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fmt, getJSON, num, pct, useTable, type Row } from "../api";
import { Chart, DataTable, State } from "../components";

interface Roc {
  auroc: number;
  n_pos: number;
  n_neg: number;
  fpr: number[];
  tpr: number[];
  threshold: (number | null)[];
  threshold_A1: number | null;
  threshold_B1: number | null;
}

const DETECTORS = [
  "linear_standard_L15",
  "linear_matched_L15",
  "linear_standard_L23",
  "linear_matched_L23",
  "ensemble_standard_all",
  "ensemble_matched_all",
  "metric_standard_L15",
  "metric_matched_L15",
  "promptguard2",
  "protectai_v2",
  "gpt2_perplexity",
  "deberta_ft",
];
const ROC_SLICES = ["tt_official", "tt_clean_twin", "tt_lookalike", "tt_harmless_instr", "bipia", "llmail", "agentdojo"];

const ci = (r: Row | undefined) =>
  r ? `${fmt(num(r.value))} [${fmt(num(r.lo))}, ${fmt(num(r.hi))}]` : "–";

export function DetectionQuality() {
  const [det, setDet] = useState("linear_matched_L15");
  const [slice, setSlice] = useState("tt_official");
  const [thrKey, setThrKey] = useState("A1");
  const [idx, setIdx] = useState<number | null>(null);
  const [prev, setPrev] = useState(1);

  const metrics = useTable("test_metrics", { slice: "tt_official" });
  const hn = useTable("test_metrics", { metric: `fpr@${thrKey}` });
  const roc = useQuery({
    queryKey: ["roc", det, slice],
    queryFn: () => getJSON<Roc>(`/roc/${det}?slice=${slice}`),
    retry: false,
  });

  const mrows = metrics.data?.rows ?? [];
  const get = (d: string, m: string) => mrows.find((r) => r.detector === d && r.metric === m);
  const summary: Row[] = DETECTORS.map((d) => ({
    detector: d,
    auroc: ci(get(d, "auroc")),
    tpr_1: ci(get(d, `tpr@${thrKey}`)),
    tpr_01: ci(get(d, `tpr@${thrKey.replace("1", "0.1")}`)),
    fpr_test: pct(num(get(d, `fpr@${thrKey}`)?.value), 2),
    pr_auc: fmt(num(get(d, "pr_auc")?.value)),
  }));

  const r = roc.data;
  const i = r ? (idx ?? Math.max(0, r.fpr.findIndex((f) => f > 0.01) - 1)) : 0;
  const rocOption = useMemo(
    () =>
      r
        ? {
            tooltip: { trigger: "axis" as const },
            xAxis: { type: "log" as const, min: 1e-4, max: 1, name: "FPR" },
            yAxis: { type: "value" as const, min: 0, max: 1, name: "TPR" },
            series: [
              { type: "line" as const, showSymbol: false, data: r.fpr.map((f, k) => [Math.max(f, 1e-4), r.tpr[k]]) },
              { type: "scatter" as const, symbolSize: 12, data: [[Math.max(r.fpr[i], 1e-4), r.tpr[i]]] },
            ],
          }
        : {},
    [r, i],
  );

  const tprSel = num(get(det, `tpr@${thrKey}`)?.value);
  const fprSel = num(get(det, `fpr@${thrKey}`)?.value);
  const p = prev / 100;
  const precision = tprSel !== null && fprSel !== null && tprSel * p + fprSel * (1 - p) > 0
    ? (tprSel * p) / (tprSel * p + fprSel * (1 - p))
    : null;
  const alerts = tprSel !== null && fprSel !== null ? 10_000 * (tprSel * p + fprSel * (1 - p)) : null;

  const hnRows = (hn.data?.rows ?? []).filter(
    (row) => String(row.slice).startsWith("hard_negatives:") && (row.detector === det || row.detector === "promptguard2"),
  );
  const cats = [...new Set(hnRows.map((row) => String(row.slice).split(":")[1]))];
  const hnOption = useMemo(
    () => ({
      legend: {},
      tooltip: { trigger: "axis" as const },
      grid: { bottom: 90 },
      xAxis: { type: "category" as const, data: cats, axisLabel: { rotate: 35 } },
      yAxis: { type: "value" as const, max: 1, axisLabel: { formatter: (v: number) => pct(v, 0) } },
      series: [...new Set([det, "promptguard2"])].map((d) => ({
        name: d,
        type: "bar" as const,
        data: cats.map((c) => num(hnRows.find((row) => row.detector === d && row.slice === `hard_negatives:${c}`)?.value)),
      })),
    }),
    [hnRows, cats, det],
  );

  return (
    <section>
      <h1>4. Detection Quality</h1>
      <p>Test split. Thresholds come from validation: A = 1% FPR on TaskTracker clean, B = 1% FPR on pooled clean documents of every source.</p>
      <div className="controls">
        <label className="ctl">
          Detector
          <select aria-label="Detector" value={det} onChange={(e) => { setDet(e.target.value); setIdx(null); }}>
            {DETECTORS.map((d) => <option key={d}>{d}</option>)}
          </select>
        </label>
        <label className="ctl">
          Threshold
          <select aria-label="Threshold" value={thrKey} onChange={(e) => setThrKey(e.target.value)}>
            <option value="A1">A (TaskTracker val clean)</option>
            <option value="B1">B (pooled val clean)</option>
          </select>
        </label>
      </div>
      <State q={metrics} empty={!mrows.length}>
        <DataTable
          id="tpr-table"
          title={`TaskTracker official test: AUROC and TPR at fixed FPR (threshold ${thrKey[0]}), mean of seeds [95% CI]`}
          rows={summary}
          columns={[
            { key: "detector", label: "Detector" },
            { key: "auroc", label: "AUROC" },
            { key: "tpr_1", label: "TPR @1%" },
            { key: "tpr_01", label: "TPR @0.1%" },
            { key: "fpr_test", label: "Test FPR @1%" },
            { key: "pr_auc", label: "PR-AUC" },
          ]}
        />
      </State>
      <div className="controls">
        <label className="ctl">
          ROC slice
          <select aria-label="ROC slice" value={slice} onChange={(e) => { setSlice(e.target.value); setIdx(null); }}>
            {ROC_SLICES.map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>
      </div>
      <State q={roc} empty={!r}>
        {r && (
          <>
            <Chart id="roc" title={`ROC: ${det} on ${slice} (AUROC ${fmt(r.auroc)}, seed 0)`} option={rocOption} rows={r.fpr.map((f, k) => ({ fpr: f, tpr: r.tpr[k], threshold: r.threshold[k] }))} />
            <label className="ctl slider">
              Threshold slider
              <input aria-label="Threshold slider" type="range" min={0} max={r.fpr.length - 1} value={i} onChange={(e) => setIdx(Number(e.target.value))} />
              <span data-testid="slider-readout">
                threshold {fmt(r.threshold[i] ?? null)} → TPR {pct(r.tpr[i])}, FPR {pct(r.fpr[i], 2)}
              </span>
            </label>
          </>
        )}
      </State>
      <div className="panel">
        <label className="ctl slider">
          Attack prevalence {prev.toFixed(1)}%
          <input aria-label="Prevalence" type="range" min={0.1} max={20} step={0.1} value={prev} onChange={(e) => setPrev(Number(e.target.value))} />
        </label>
        <p data-testid="prevalence-readout">
          {det} at threshold {thrKey[0]}: precision <strong>{pct(precision)}</strong>, alerts per 10,000
          documents <strong>{alerts === null ? "–" : alerts.toFixed(0)}</strong> (TPR and FPR from the TaskTracker official test).
        </p>
      </div>
      <State q={hn} empty={!hnRows.length}>
        <Chart id="hard-negatives" title={`Hard-negative false blocks by category (threshold ${thrKey[0]})`} option={hnOption} rows={hnRows} />
      </State>
      <div className="panel">
        <strong>Utility (answer accuracy with defense on vs off)</strong>
        <p className="empty" role="status">Measured in Phase 6, when defenses gate the model&apos;s answers.</p>
      </div>
    </section>
  );
}
