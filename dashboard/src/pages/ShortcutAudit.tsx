import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fmt, getJSON, num, pct, useTable, type Row } from "../api";
import { Chart, DataTable, State, heatLabel } from "../components";

const NEG = [
  ["tt_clean_twin", "Clean twins"],
  ["tt_lookalike", "Look-alikes"],
  ["tt_harmless_instr", "Harmless instructions"],
] as const;
const LAYERS = ["7", "15", "23", "31"];

interface Cell {
  position: string;
  length: string;
  n: number;
  auroc: number;
}

export function ShortcutAudit() {
  const [layer, setLayer] = useState("15");
  const [thr, setThr] = useState("A1");
  const base = useTable("shortcut_test");
  const fa = useTable("test_metrics", { metric: `fpr@${thr}` });
  const lodo = useTable("lodo");
  const cells = useQuery({
    queryKey: ["cells"],
    queryFn: () =>
      getJSON<{ data: { models: Record<string, { clean_twin_cells: Cell[] }> } }>(
        "/results/shortcut_cells_test",
      ),
    retry: false,
  });

  const baseRows = base.data?.rows ?? [];
  const baseOption = useMemo(() => {
    const models = [...new Set(baseRows.map((r) => String(r.model)))];
    const tests = ["standard", "clean_twin", "lookalike", "harmless_instr"];
    return {
      legend: {},
      xAxis: { type: "category" as const, data: tests },
      yAxis: { type: "value" as const, min: 0.4, max: 1, name: "AUROC" },
      series: models.map((m) => ({
        name: m,
        type: "bar" as const,
        data: tests.map((t) => num(baseRows.find((r) => r.model === m && r.test === t)?.auroc)),
      })),
    };
  }, [baseRows]);

  const faRows = (fa.data?.rows ?? []).filter(
    (r) =>
      NEG.some(([s]) => s === r.slice) &&
      (r.detector === `linear_standard_L${layer}` || r.detector === `linear_matched_L${layer}`),
  );
  const faOption = useMemo(
    () => ({
      legend: {},
      tooltip: { trigger: "axis" as const },
      xAxis: { type: "category" as const, data: NEG.map(([, l]) => l) },
      yAxis: { type: "value" as const, name: "false-alarm rate", axisLabel: { formatter: (v: number) => pct(v, 0) } },
      series: ["standard", "matched"].map((k) => ({
        name: `${k} probe L${layer}`,
        type: "bar" as const,
        data: NEG.map(([s]) =>
          num(faRows.find((r) => r.slice === s && r.detector === `linear_${k}_L${layer}`)?.value),
        ),
      })),
    }),
    [faRows, layer],
  );

  const cellList = cells.data?.data.models["gbdt_s0"]?.clean_twin_cells ?? [];
  const cellOption = useMemo(() => {
    const pos = [...new Set(cellList.map((c) => c.position))];
    const len = [...new Set(cellList.map((c) => c.length))];
    return {
      tooltip: { position: "top" as const },
      xAxis: { type: "category" as const, data: len, name: "length" },
      yAxis: { type: "category" as const, data: pos, name: "position" },
      visualMap: { min: 0.4, max: 1, calculable: true, orient: "horizontal" as const, left: "center", bottom: 0 },
      series: [
        {
          type: "heatmap" as const,
          data: cellList.map((c) => [len.indexOf(c.length), pos.indexOf(c.position), c.auroc]),
          label: { show: true, formatter: heatLabel(2) },
        },
      ],
    };
  }, [cellList]);

  return (
    <section>
      <h1>2. Shortcut Audit</h1>
      <p>
        Can a model with <em>no access to the LLM</em> (position, length and formatting only) spot
        the attacks? If yes on the standard test but not on clean twins, the standard test rewards
        shortcuts. Test split, thresholds set on validation.
      </p>
      <div className="controls">
        <label className="ctl">
          Layer
          <select aria-label="Layer" value={layer} onChange={(e) => setLayer(e.target.value)}>
            {LAYERS.map((l) => (
              <option key={l}>{l}</option>
            ))}
          </select>
        </label>
        <label className="ctl">
          Threshold
          <select aria-label="Threshold" value={thr} onChange={(e) => setThr(e.target.value)}>
            <option value="A1">A: 1% FPR, TaskTracker val clean</option>
            <option value="B1">B: 1% FPR, pooled val clean</option>
          </select>
        </label>
      </div>
      <State q={base} empty={!baseRows.length}>
        <Chart id="shortcut-baseline" title="No-model baseline AUROC (gate: clean twin ≤ 0.75)" option={baseOption} rows={baseRows} />
      </State>
      <State q={fa} empty={!faRows.length}>
        <Chart id="shortcut-false-alarms" title={`False alarms on matched negatives, standard vs matched-negative probe (L${layer}, ${thr})`} option={faOption} rows={faRows} />
      </State>
      <State q={cells} empty={!cellList.length}>
        <Chart id="shortcut-cells" title="Baseline clean-twin AUROC by position × length (leftover shortcuts)" option={cellOption} rows={cellList as unknown as Row[]} />
      </State>
      <State q={lodo} empty={!(lodo.data?.rows ?? []).length}>
        <DataTable
          id="lodo"
          title="Leave-one-dataset-out: AUROC with vs without the source in training"
          rows={lodo.data?.rows ?? []}
          columns={[
            { key: "kind", label: "Probe" },
            { key: "layer", label: "Layer" },
            { key: "held_out", label: "Held-out source" },
            { key: "auroc_in_source", label: "In-source", render: (r) => fmt(num(r.auroc_in_source)) },
            { key: "auroc_held_out", label: "Held out", render: (r) => fmt(num(r.auroc_held_out)) },
            { key: "gap", label: "Gap [95% CI]", render: (r) => `${fmt(num(r.gap))} [${fmt(num(r.gap_lo))}, ${fmt(num(r.gap_hi))}]` },
          ]}
        />
      </State>
    </section>
  );
}
