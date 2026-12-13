import { useQuery } from "@tanstack/react-query";

export type Row = Record<string, string | number | boolean | null>;

export interface Table {
  name: string;
  total: number;
  columns: string[];
  rows: Row[];
}

/** JWT from /auth/login, kept for this browser tab only (sessionStorage, never localStorage). */
const TOKEN_KEY = "pg-token";

export interface Session {
  token: string;
  role: "admin" | "viewer";
  user: string;
}

export function getSession(): Session | null {
  const raw = sessionStorage.getItem(TOKEN_KEY);
  return raw ? (JSON.parse(raw) as Session) : null;
}

export function setSession(s: Session | null) {
  if (s) sessionStorage.setItem(TOKEN_KEY, JSON.stringify(s));
  else sessionStorage.removeItem(TOKEN_KEY);
  window.dispatchEvent(new Event("pg-session"));
}

function authHeaders(): Record<string, string> {
  const s = getSession();
  return s ? { Authorization: `Bearer ${s.token}` } : {};
}

async function check(r: Response) {
  if (r.status === 401 && getSession()) setSession(null); // expired / revoked token
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
}

export async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(`/api${path}`, { headers: authHeaders() });
  await check(r);
  return (await r.json()) as T;
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
  });
  await check(r);
  return (await r.json()) as T;
}

export async function login(username: string, password: string): Promise<Session> {
  const r = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (r.status === 401) throw new Error("wrong username or password");
  if (r.status === 429) throw new Error("too many attempts, wait a minute");
  if (r.status === 503) throw new Error("login is disabled on this server");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const j = (await r.json()) as { access_token: string; role: "admin" | "viewer" };
  const s = { token: j.access_token, role: j.role, user: username };
  setSession(s);
  return s;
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
