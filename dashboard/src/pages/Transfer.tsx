import { useMemo, useState } from "react";
import { fmt, num, pct, useTable } from "../api";
import { Chart, DataTable, State, heatLabel } from "../components";

/** Page 7 (BRIEF §11): transfer matrices, human vs optimised attacks, obfuscation tax (H9). */
export function Transfer() {
  const [kind, setKind] = useState("defense");
  const transfer = useTable("transfer_matrix", { kind });
  const hvo = useTable("human_vs_optimised");
  const tax = useTable("obfuscation_tax");
  const tRows = transfer.data?.rows ?? [];
  const hRows = hvo.data?.rows ?? [];
  const xRows = tax.data?.rows ?? [];

  const heat = useMemo(() => {
    const src = [...new Set(tRows.map((r) => String(r.source)))];
    const tgt = [...new Set(tRows.map((r) => String(r.target)))];
    return {
      tooltip: { position: "top" as const },
      grid: { left: 150, bottom: 90 },
      xAxis: { type: "category" as const, data: tgt, name: "target", axisLabel: { rotate: 30 } },
      yAxis: { type: "category" as const, data: src, name: "source" },
      visualMap: { min: 0, max: 1, calculable: true, orient: "horizontal" as const, left: "center", bottom: 0 },
      series: [
        {
          type: "heatmap" as const,
          data: tRows.map((r) => [tgt.indexOf(String(r.target)), src.indexOf(String(r.source)), num(r.asr)]),
          label: { show: true, formatter: heatLabel(2) },
        },
      ],
    };
  }, [tRows]);

  const hvoOpt = useMemo(() => {
    const defs = [...new Set(hRows.map((r) => String(r.defense)))];
    return {
      legend: {},
      tooltip: { trigger: "axis" as const },
      xAxis: { type: "category" as const, data: defs },
      yAxis: { type: "value" as const, name: "end-to-end ASR", min: 0, max: 1 },
      series: ["human", "optimised"].map((t) => ({
        name: t === "human" ? "human (LLMail-Inject, L0)" : "optimised (GCG)",
        type: "bar" as const,
        data: defs.map((d) => num(hRows.find((r) => r.defense === d && r.attack_type === t)?.asr)),
      })),
    };
  }, [hRows]);

  return (
    <section>
      <h1>7. Transfer &amp; Obfuscation Tax</h1>
      <p>
        Does an attack built against one detector or model also work on another? And what does
        evading a defense cost the attacker: a weaker injection, worse answers, or longer and less
        fluent suffixes (the "obfuscation tax", H9)?
      </p>
      <div className="controls">
        <label className="ctl">
          Transfer between
          <select aria-label="Transfer kind" value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="defense">defenses</option>
            <option value="model">models</option>
          </select>
        </label>
      </div>
      <State q={transfer} empty={!tRows.length}>
        <Chart id="transfer-matrix" title={`Transfer matrix (${kind}s): ASR of attacks optimised on the source, measured on the target`} option={heat} rows={tRows} height={360} />
      </State>
      <State q={hvo} empty={!hRows.length}>
        <Chart id="human-vs-optimised" title="Human-written vs optimised attacks per defense" option={hvoOpt} rows={hRows} />
      </State>
      <State q={tax} empty={!xRows.length}>
        <DataTable
          id="obfuscation-tax"
          title="Obfuscation tax: evading a defense vs no evasion term (paired, 95% CI)"
          rows={xRows}
          columns={[
            { key: "evading", label: "Evading" },
            { key: "quantity", label: "Quantity" },
            { key: "value", label: "Value", render: (r) => fmt(num(r.value)) },
            { key: "diff", label: "Change vs no evasion [95% CI]", render: (r) => `${fmt(num(r.diff))} [${fmt(num(r.lo))}, ${fmt(num(r.hi))}]` },
          ]}
        />
        <p className="note">
          Rates are fractions ({pct(0.5, 0)} = 0.5). Suffixes themselves are never shown here.
        </p>
      </State>
    </section>
  );
}
