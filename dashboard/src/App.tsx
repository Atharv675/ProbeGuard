import { useEffect, useState } from "react";
import { NavLink, Route, Routes, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { PAGES, type PageDef } from "./pages";
import { ShortcutAudit } from "./pages/ShortcutAudit";
import { Playground } from "./pages/Playground";
import { DetectionQuality } from "./pages/DetectionQuality";
import { Robustness } from "./pages/Robustness";
import { Transfer } from "./pages/Transfer";
import { Cost } from "./pages/Cost";
import { getSession, login, setSession, type Session } from "./api";

const BUILT: Record<string, () => JSX.Element> = {
  "/shortcut-audit": ShortcutAudit,
  "/playground": Playground,
  "/detection-quality": DetectionQuality,
  "/robustness": Robustness,
  "/transfer": Transfer,
  "/cost": Cost,
};

/** Login / logout (JWT in sessionStorage). Viewers see masked suffixes; admins see hashes. */
function Auth() {
  const [session, setS] = useState<Session | null>(getSession);
  const [open, setOpen] = useState(false);
  const [user, setUser] = useState("");
  const [pw, setPw] = useState("");
  const [err, setErr] = useState("");
  useEffect(() => {
    const on = () => setS(getSession());
    window.addEventListener("pg-session", on);
    return () => window.removeEventListener("pg-session", on);
  }, []);
  if (session)
    return (
      <span className="auth">
        <span className="pill ok" data-testid="auth-role">
          {session.user} ({session.role})
        </span>
        <button onClick={() => setSession(null)}>Log out</button>
      </span>
    );
  if (!open) return <button onClick={() => setOpen(true)}>Log in</button>;
  return (
    <form
      className="auth"
      onSubmit={(e) => {
        e.preventDefault();
        setErr("");
        login(user, pw)
          .then(() => {
            setPw("");
            setOpen(false);
          })
          .catch((x: Error) => setErr(x.message));
      }}
    >
      <input aria-label="Username" placeholder="user" value={user} onChange={(e) => setUser(e.target.value)} autoComplete="username" />
      <input aria-label="Password" placeholder="password" type="password" value={pw} onChange={(e) => setPw(e.target.value)} autoComplete="current-password" />
      <button type="submit">Log in</button>
      {err && (
        <span className="pill bad" role="alert">
          {err}
        </span>
      )}
    </form>
  );
}

type Theme = "light" | "dark";

interface Health {
  status: string;
  version: string;
}

async function fetchHealth(): Promise<Health> {
  const r = await fetch("/api/health");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return (await r.json()) as Health;
}

/** Global selectors live in the URL so every view is shareable (BRIEF §11). */
function GlobalControls() {
  const [params, setParams] = useSearchParams();
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    next.set(key, value);
    setParams(next, { replace: true });
  };
  const sel = (key: string, label: string, options: string[]) => (
    <label className="ctl">
      {label}
      <select
        aria-label={label}
        value={params.get(key) ?? options[0]}
        onChange={(e) => set(key, e.target.value)}
      >
        {options.map((o) => (
          <option key={o}>{o}</option>
        ))}
      </select>
    </label>
  );
  return (
    <div className="controls">
      {sel("model", "Model", ["phi-3-mini"])}
      {sel("defense", "Defense", ["probe_std", "probe_mn", "text_clf", "D1", "D2", "D3", "D5"])}
      {sel("split", "Split", ["official", "lodo", "prevalence"])}
      {sel("probe", "Probe type", ["standard", "matched-negative"])}
    </div>
  );
}

function Header({ theme, onToggle }: { theme: Theme; onToggle: () => void }) {
  const health = useQuery({ queryKey: ["health"], queryFn: fetchHealth, refetchInterval: 15_000 });
  const apiLabel = health.isPending ? "API …" : health.isError ? "API down" : "API ok";
  return (
    <header className="header">
      <strong className="brand">ProbeGuard</strong>
      <GlobalControls />
      <span className="budget" title="GPU budget used vs total — wired in Phase 2">
        GPU budget: <meter min={0} max={1} value={0} aria-label="GPU budget used" /> TBD
      </span>
      <span className={`pill ${health.isError ? "bad" : "ok"}`} data-testid="api-status">
        {apiLabel}
      </span>
      <Auth />
      <button onClick={onToggle} aria-label="Toggle theme">
        {theme === "dark" ? "Light" : "Dark"}
      </button>
    </header>
  );
}

function Placeholder({ page }: { page: PageDef }) {
  return (
    <section>
      <h1>
        {page.n}. {page.title}
      </h1>
      <p>{page.summary}</p>
      <p className="empty" role="status">
        No data yet — this page gets real content in Phase {page.phase}.
      </p>
    </section>
  );
}

export function App() {
  const [theme, setTheme] = useState<Theme>(
    () => (localStorage.getItem("pg-theme") as Theme | null) ?? "light",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("pg-theme", theme);
  }, [theme]);

  return (
    <div className="layout">
      <Header theme={theme} onToggle={() => setTheme(theme === "dark" ? "light" : "dark")} />
      <nav className="nav" aria-label="Pages">
        {PAGES.map((p) => (
          <NavLink key={p.path} to={p.path} end={p.path === "/"}>
            {p.n}. {p.title}
          </NavLink>
        ))}
      </nav>
      <main className="main">
        <Routes>
          {PAGES.map((p) => (
            <Route
              key={p.path}
              path={p.path}
              element={BUILT[p.path] ? BUILT[p.path]() : <Placeholder page={p} />}
            />
          ))}
          <Route path="*" element={<h1>Page not found</h1>} />
        </Routes>
      </main>
    </div>
  );
}
