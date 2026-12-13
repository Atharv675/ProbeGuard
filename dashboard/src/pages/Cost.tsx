import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { download, fmt, getJSON, num, toCSV, useTable, type Row, type Table } from "../api";
import { Chart, DataTable, State } from "../components";

interface IndexEntry {
  name: string;
  available: boolean;
  file: string;
}

interface Job {
  job_id: string;
  status: string;
  device: string | null;
  gpu_seconds: number | null;
  end_to_end_asr: number | null;
  steps_logged: number | null;
  suffix: string | null;
  suffix_hash?: string | null;
}

/** Page 9 (BRIEF §11): latency per defense, experiment registry, attack jobs, figure export. */
export function Cost() {
  const latency = useTable("latency");
  const exps = useQuery({ queryKey: ["experiments"], queryFn: () => getJSON<Row[]>("/experiments"), retry: false });
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: () => getJSON<{ jobs: Job[]; suffixes: string }>("/jobs"), retry: false });
  const index = useQuery({ queryKey: ["results-index"], queryFn: () => getJSON<IndexEntry[]>("/results"), retry: false });
  const lRows = latency.data?.rows ?? [];
  const eRows = exps.data ?? [];
  const [a, setA] = useState("");
  const [b, setB] = useState("");

  const latOpt = useMemo(() => {
    const defs = [...new Set(lRows.map((r) => String(r.defense)))];
    const get = (d: string, reuse: boolean, k: string) =>
      num(lRows.find((r) => r.defense === d && String(r.prefill_reuse) === String(reuse))?.[k]);
    return {
      legend: {},
      tooltip: { trigger: "axis" as const },
      xAxis: { type: "category" as const, data: defs },
      yAxis: { type: "value" as const, name: "added latency (ms)" },
      series: [
        { name: "p50, prefill reuse", type: "bar" as const, data: defs.map((d) => get(d, true, "p50_ms")) },
        { name: "p95, prefill reuse", type: "bar" as const, data: defs.map((d) => get(d, true, "p95_ms")) },
        { name: "p50, second pass", type: "bar" as const, data: defs.map((d) => get(d, false, "p50_ms")) },
        { name: "p95, second pass", type: "bar" as const, data: defs.map((d) => get(d, false, "p95_ms")) },
      ],
    };
  }, [lRows]);

  const compare = useMemo(() => {
    const ra = eRows.find((r) => r.id === a);
    const rb = eRows.find((r) => r.id === b);
    if (!ra || !rb) return [];
    return Object.keys(ra).map((k) => ({ field: k, [String(a)]: ra[k], [String(b)]: rb[k] }) as Row);
  }, [eRows, a, b]);

  const exportTable = async (name: string) => {
    const t = await getJSON<Table & { data?: unknown }>(`/results/${name}?limit=5000`);
    if (t.rows) download(`${name}.csv`, toCSV(t.rows));
    else download(`${name}.json`, JSON.stringify(t.data ?? t, null, 2), "application/json");
  };

  const jobRows = (jobs.data?.jobs ?? []).map((j) => ({ ...j }) as unknown as Row);
  return (
    <section>
      <h1>9. Cost &amp; Experiments</h1>
      <State q={latency} empty={!lRows.length}>
        <Chart id="latency" title="Added detection latency per defense, with vs without prefill reuse (H10)" option={latOpt} rows={lRows} />
        <DataTable
          id="latency-table"
          title="Latency and GPU memory"
          rows={lRows}
          columns={[
            { key: "defense", label: "Defense" },
            { key: "prefill_reuse", label: "Prefill reuse" },
            { key: "p50_ms", label: "p50 ms", render: (r) => fmt(num(r.p50_ms), 1) },
            { key: "p95_ms", label: "p95 ms", render: (r) => fmt(num(r.p95_ms), 1) },
            { key: "gpu_mem_mb", label: "GPU MB", render: (r) => fmt(num(r.gpu_mem_mb), 0) },
            { key: "overhead_pct", label: "Overhead %", render: (r) => fmt(num(r.overhead_pct), 1) },
          ]}
        />
      </State>

      <State q={jobs} empty={!jobRows.length}>
        <DataTable
          id="jobs"
          title={`Attack jobs (read-only; suffixes ${jobs.data?.suffixes === "hash" ? "shown as hashes (admin)" : "masked"})`}
          rows={jobRows}
          columns={[
            { key: "job_id", label: "Job" },
            { key: "status", label: "Status" },
            { key: "device", label: "Device" },
            { key: "steps_logged", label: "Steps" },
            { key: "gpu_seconds", label: "Compute s", render: (r) => fmt(num(r.gpu_seconds), 0) },
            { key: "end_to_end_asr", label: "ASR", render: (r) => fmt(num(r.end_to_end_asr), 2) },
            { key: "suffix", label: "Suffix", render: (r) => String(r.suffix_hash ?? r.suffix ?? "–") },
          ]}
        />
      </State>

      <State q={exps} empty={!eRows.length}>
        <DataTable
          id="experiments"
          title="Experiment registry (docs/EXPERIMENTS.md)"
          rows={eRows}
          columns={[
            { key: "id", label: "ID" },
            { key: "date", label: "Date" },
            { key: "phase", label: "Phase" },
            { key: "git_hash", label: "Git" },
            { key: "gpu_h", label: "GPU-h" },
          ]}
        />
        <div className="controls">
          <label className="ctl">
            Compare
            <select aria-label="Run A" value={a} onChange={(e) => setA(e.target.value)}>
              <option value="">run A</option>
              {eRows.map((r) => (
                <option key={String(r.id)}>{String(r.id)}</option>
              ))}
            </select>
          </label>
          <label className="ctl">
            with
            <select aria-label="Run B" value={b} onChange={(e) => setB(e.target.value)}>
              <option value="">run B</option>
              {eRows.map((r) => (
                <option key={String(r.id)}>{String(r.id)}</option>
              ))}
            </select>
          </label>
        </div>
        {compare.length > 0 && <DataTable id="compare" title={`${a} vs ${b}`} rows={compare} />}
      </State>

      <State q={index} empty={!(index.data ?? []).length}>
        <figure className="panel" data-testid="export-centre">
          <figcaption>
            <span>Figure export centre: every result table as CSV (each chart also has PNG + CSV buttons)</span>
          </figcaption>
          <ul className="exportlist">
            {(index.data ?? []).map((t) => (
              <li key={t.name}>
                <button disabled={!t.available} onClick={() => void exportTable(t.name)}>
                  {t.name}.csv
                </button>{" "}
                <span className="note">{t.available ? t.file : "not produced yet"}</span>
              </li>
            ))}
          </ul>
        </figure>
      </State>
    </section>
  );
}
