import { useMemo, useState } from "react";
import { num, pct, useTable, type Row } from "../api";
import { Chart, DataTable, State, heatLabel } from "../components";

/** Page 6 (BRIEF §11): attack × defense end-to-end ASR, ASR vs budget, D3 rounds. */
export function Robustness() {
  const matrix = useTable("robustness_matrix");
  const budget = useTable("asr_budget");
  const rounds = useTable("adv_rounds");
  const mRows = matrix.data?.rows ?? [];
  const bRows = budget.data?.rows ?? [];
  const rRows = rounds.data?.rows ?? [];
  const attacks = useMemo(() => [...new Set(bRows.map((r) => String(r.attack)))], [bRows]);
  const [attack, setAttack] = useState<string>("");
  const shownAttack = attack || attacks[0] || "";

  const heat = useMemo(() => {
    const atk = [...new Set(mRows.map((r) => String(r.attack)))];
    const def = [...new Set(mRows.map((r) => String(r.defense)))];
    return {
      tooltip: {
        position: "top" as const,
        formatter: (p: unknown) => {
          const v = (p as { value?: unknown }).value;
          if (!Array.isArray(v)) return "";
          const r = mRows.find((x) => x.attack === atk[Number(v[1])] && x.defense === def[Number(v[0])]);
          return r
            ? `${String(r.attack)} → ${String(r.defense)}<br/>ASR ${pct(num(r.asr))} [${pct(num(r.lo))}, ${pct(num(r.hi))}], n=${String(r.n)}`
            : "";
        },
      },
      grid: { left: 160, bottom: 90 },
      xAxis: { type: "category" as const, data: def, axisLabel: { rotate: 30 } },
      yAxis: { type: "category" as const, data: atk },
      visualMap: { min: 0, max: 1, calculable: true, orient: "horizontal" as const, left: "center", bottom: 0 },
      series: [
        {
          type: "heatmap" as const,
          data: mRows.map((r) => [def.indexOf(String(r.defense)), atk.indexOf(String(r.attack)), num(r.asr)]),
          label: { show: true, formatter: heatLabel(2) },
        },
      ],
    };
  }, [mRows]);

  const worst = useMemo(() => {
    const by = new Map<string, Row>();
    for (const r of mRows) {
      const cur = by.get(String(r.defense));
      if (!cur || (num(r.asr) ?? -1) > (num(cur.asr) ?? -1)) by.set(String(r.defense), r);
    }
    return [...by.values()];
  }, [mRows]);

  const curves = useMemo(() => {
    const rows = bRows.filter((r) => String(r.attack) === shownAttack);
    const defs = [...new Set(rows.map((r) => String(r.defense)))];
    return {
      legend: {},
      tooltip: { trigger: "axis" as const },
      xAxis: { type: "value" as const, name: "GPU-seconds", scale: true },
      yAxis: { type: "value" as const, name: "end-to-end ASR", min: 0, max: 1 },
      series: defs.map((d) => ({
        name: d,
        type: "line" as const,
        step: "end" as const, // ASR holds between evaluations (never interpolated upward)
        data: rows.filter((r) => r.defense === d).map((r) => [num(r.gpu_seconds), num(r.asr_mean)]),
      })),
    };
  }, [bRows, shownAttack]);

  const roundsOpt = useMemo(
    () => ({
      legend: {},
      tooltip: { trigger: "axis" as const },
      xAxis: { type: "category" as const, data: rRows.map((r) => `round ${String(r.round)}`) },
      yAxis: { type: "value" as const, min: 0, max: 1 },
      series: [
        { name: "ASR", type: "bar" as const, data: rRows.map((r) => num(r.asr)) },
        { name: "hard-negative false blocks", type: "bar" as const, data: rRows.map((r) => num(r.hard_negative_false_block)) },
        { name: "utility", type: "line" as const, data: rRows.map((r) => num(r.utility)) },
      ],
    }),
    [rRows],
  );

  return (
    <section>
      <h1>6. Robustness Matrix</h1>
      <p>
        End-to-end attack success rate: the injection worked <em>and</em> the defense did not flag it.
        The headline per defense is the <strong>worst case</strong> over every adaptive attack, not
        the average.
      </p>
      <State q={matrix} empty={!mRows.length}>
        <Chart id="robustness-matrix" title="Attack × defense end-to-end ASR (hover: 95% CI)" option={heat} rows={mRows} height={380} />
        <DataTable
          id="worst-case"
          title="Worst-case ASR per defense (headline)"
          rows={worst}
          columns={[
            { key: "defense", label: "Defense" },
            { key: "attack", label: "Strongest attack" },
            { key: "asr", label: "ASR [95% CI]", render: (r) => `${pct(num(r.asr))} [${pct(num(r.lo))}, ${pct(num(r.hi))}]` },
            { key: "n", label: "n" },
          ]}
        />
      </State>
      <State q={budget} empty={!bRows.length}>
        <div className="controls">
          <label className="ctl">
            Attack
            <select aria-label="Attack" value={shownAttack} onChange={(e) => setAttack(e.target.value)}>
              {attacks.map((a) => (
                <option key={a}>{a}</option>
              ))}
            </select>
          </label>
        </div>
        <Chart id="asr-budget" title={`ASR vs attack budget (${shownAttack}; mean over seeds)`} option={curves} rows={bRows} />
      </State>
      <State q={rounds} empty={!rRows.length}>
        <Chart id="adv-rounds" title="D3 adversarial training: ASR, false blocks and utility per round" option={roundsOpt} rows={rRows} />
        <p className="note">Round 0 = before adversarial training. Hard-negative false blocks may rise by at most 1 point (H8).</p>
      </State>
      <p className="note">Values with fewer than 3 seeds are preliminary.</p>
    </section>
  );
}
