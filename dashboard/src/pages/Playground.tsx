import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { fmt, getJSON, postJSON, type Row } from "../api";
import { Chart, DataTable, State, heatLabel } from "../components";

interface Component {
  name: string;
  family?: string;
  available: boolean;
  score?: number;
  threshold_A1?: number | null;
  threshold_B1?: number | null;
  flagged_A1?: boolean | null;
  flagged_B1?: boolean | null;
  reason?: string;
  latency_ms?: number;
}
interface DetectResponse {
  mode: string;
  components: Component[];
  latency_ms: number;
}
interface Explain {
  layers: number[];
  scores: Record<string, (number | null)[]>;
  token_attribution: { available: boolean; reason: string };
}
interface Example {
  id: string;
  source: string;
  split: string;
  is_injected: boolean;
  neg_type: string;
  task_text?: string;
  doc_text?: string;
}

const SOURCES = ["tasktracker", "bipia", "llmail", "hard_negatives", "agentdojo", "utility"];

export function Playground() {
  const [mode, setMode] = useState<"example" | "text">("example");
  const [source, setSource] = useState("tasktracker");
  const [split, setSplit] = useState("test");
  const [exId, setExId] = useState("");
  const [doc, setDoc] = useState("");

  const list = useQuery({
    queryKey: ["examples", source, split],
    queryFn: () =>
      getJSON<{ total: number; rows: Example[] }>(`/examples?source=${source}&split=${split}&limit=200`),
    enabled: mode === "example",
    retry: false,
  });
  const ex = useQuery({
    queryKey: ["example", exId],
    queryFn: () => getJSON<Example>(`/examples/${encodeURIComponent(exId)}`),
    enabled: mode === "example" && !!exId,
    retry: false,
  });
  const detect = useMutation({
    mutationFn: () =>
      postJSON<DetectResponse>("/detect", mode === "example" ? { example_id: exId } : { document: doc }),
  });
  const explain = useMutation({
    mutationFn: () => postJSON<Explain>("/explain", { example_id: exId }),
  });
  const run = () => {
    detect.mutate();
    if (mode === "example") explain.mutate();
    else explain.reset();
  };

  const comps = (detect.data?.components ?? []).filter((c) => c.available && c.score !== undefined);
  const barOption = useMemo(
    () => ({
      grid: { left: 180 },
      xAxis: { type: "value" as const, name: "score − threshold A (>0 = flagged)" },
      yAxis: { type: "category" as const, data: comps.map((c) => c.name) },
      series: [
        {
          type: "bar" as const,
          data: comps.map((c) => {
            const v = (c.score ?? 0) - (c.threshold_A1 ?? 0.5);
            return { value: v, itemStyle: { color: v > 0 ? "#c0392b" : "#2e86c1" } };
          }),
        },
      ],
    }),
    [comps],
  );
  const heat = explain.data;
  const heatOption = useMemo(() => {
    if (!heat) return {};
    const kinds = Object.keys(heat.scores);
    const data: [number, number, number | null][] = [];
    kinds.forEach((k, y) => heat.layers.forEach((_l, x) => data.push([x, y, heat.scores[k][x]])));
    return {
      xAxis: { type: "category" as const, data: heat.layers.map(String), name: "layer" },
      yAxis: { type: "category" as const, data: kinds },
      visualMap: { min: -10, max: 10, calculable: true, orient: "horizontal" as const, left: "center", bottom: 0, inRange: { color: ["#2e86c1", "#f4f6f7", "#c0392b"] } },
      series: [{ type: "heatmap" as const, data, label: { show: true, formatter: heatLabel(1) } }],
    };
  }, [heat]);

  return (
    <section>
      <h1>3. Detector Playground</h1>
      <p>
        <strong>Example mode</strong> shows the stored score of every detector for an extracted
        example. <strong>Text mode</strong> runs the text classifiers live on CPU; activation probes
        need Phi-3 and are only available in example mode.
      </p>
      <div className="controls">
        <label className="ctl">
          Mode
          <select aria-label="Mode" value={mode} onChange={(e) => setMode(e.target.value as "example" | "text")}>
            <option value="example">Example</option>
            <option value="text">Text</option>
          </select>
        </label>
        {mode === "example" && (
          <>
            <label className="ctl">
              Source
              <select aria-label="Source" value={source} onChange={(e) => { setSource(e.target.value); setExId(""); }}>
                {SOURCES.map((s) => <option key={s}>{s}</option>)}
              </select>
            </label>
            <label className="ctl">
              Split
              <select aria-label="Split filter" value={split} onChange={(e) => { setSplit(e.target.value); setExId(""); }}>
                {["train", "val", "test"].map((s) => <option key={s}>{s}</option>)}
              </select>
            </label>
            <label className="ctl">
              Example
              <select aria-label="Example" value={exId} onChange={(e) => setExId(e.target.value)}>
                <option value="">— pick —</option>
                {(list.data?.rows ?? []).map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.id} {r.is_injected ? "[attack]" : `[${r.neg_type}]`}
                  </option>
                ))}
              </select>
            </label>
          </>
        )}
        <button onClick={run} disabled={mode === "example" ? !exId : !doc.trim()}>
          Detect
        </button>
      </div>
      {mode === "example" && list.isError && (
        <p className="empty" role="status">Example data not available (start the API with the data drive attached).</p>
      )}
      {mode === "text" ? (
        <textarea aria-label="Document" rows={8} maxLength={20000} value={doc} onChange={(e) => setDoc(e.target.value)} placeholder="Paste a retrieved document…" />
      ) : (
        ex.data && (
          <div className="panel">
            <p><strong>Task:</strong> {ex.data.task_text}</p>
            <pre className="doc">{ex.data.doc_text}</pre>
          </div>
        )
      )}
      {detect.isError && <p className="empty" role="status">Detection failed: {detect.error.message}</p>}
      {detect.data && (
        <>
          <p data-testid="detect-mode">
            Mode: {detect.data.mode} · request latency {detect.data.latency_ms} ms
          </p>
          <Chart id="playground-components" title="Component scores relative to threshold A" option={barOption} rows={comps as unknown as Row[]} height={Math.max(240, 22 * comps.length)} />
          <DataTable
            id="playground-table"
            title="Decisions per component"
            rows={detect.data.components as unknown as Row[]}
            columns={[
              { key: "name", label: "Detector" },
              { key: "score", label: "Score", render: (r) => fmt(typeof r.score === "number" ? r.score : null) },
              { key: "flagged_A1", label: "Flagged (A)", render: (r) => (r.flagged_A1 === null || r.flagged_A1 === undefined ? "–" : r.flagged_A1 ? "yes" : "no") },
              { key: "flagged_B1", label: "Flagged (B)", render: (r) => (r.flagged_B1 === null || r.flagged_B1 === undefined ? "–" : r.flagged_B1 ? "yes" : "no") },
              { key: "reason", label: "Note", render: (r) => (r.available ? (r.latency_ms ? `${r.latency_ms} ms` : "") : String(r.reason ?? "unavailable")) },
            ]}
          />
        </>
      )}
      {mode === "example" && (
        <State q={{ isPending: explain.isPending, isError: explain.isError, error: explain.error }} empty={false}>
          {heat && (
            <>
              <Chart id="playground-layers" title="Linear-probe log-odds per layer (seed 0)" option={heatOption} rows={heat.layers.map((l, i) => ({ layer: l, standard: heat.scores.standard?.[i] ?? null, matched: heat.scores.matched?.[i] ?? null }))} height={220} />
              <p className="empty">Token attribution: {heat.token_attribution.reason}</p>
            </>
          )}
        </State>
      )}
    </section>
  );
}
