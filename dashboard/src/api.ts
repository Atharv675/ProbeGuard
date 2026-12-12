import { useQuery } from "@tanstack/react-query";

export type Row = Record<string, string | number | boolean | null>;

export interface Table {
  name: string;
  total: number;
  columns: string[];
  rows: Row[];
}

export async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(`/api${path}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return (await r.json()) as T;
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return (await r.json()) as T;
}

/** One result table from /results/{name}, optionally filtered by column values. */
export function useTable(name: string, filters: Record<string, string> = {}) {
  const qs = new URLSearchParams({ limit: "5000", ...filters }).toString();
  return useQuery({
    queryKey: ["results", name, qs],
    queryFn: () => getJSON<Table>(`/results/${name}?${qs}`),
    retry: false,
  });
}

export function num(v: Row[string] | undefined): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function pct(v: number | null | undefined, digits = 1): string {
  return v === null || v === undefined ? "–" : `${(100 * v).toFixed(digits)}%`;
}

export function fmt(v: number | null | undefined, digits = 3): string {
  return v === null || v === undefined ? "–" : v.toFixed(digits);
}

export function toCSV(rows: Row[]): string {
  if (!rows.length) return "";
  const cols = Object.keys(rows[0]);
  const esc = (v: unknown) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\n");
}

export function download(filename: string, content: string | Blob, type = "text/csv") {
  const blob = typeof content === "string" ? new Blob([content], { type }) : content;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}
