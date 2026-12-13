import { expect, test, type Page, type Route } from "@playwright/test";

/** Pages 6, 7, 9 and login against a mocked API (no attack has run yet: synthetic rows). */
const tables: Record<string, Record<string, unknown>[]> = {
  robustness_matrix: [
    { attack: "L2 GCG", defense: "probe_std", knowledge_level: "L2", asr: 0.94, lo: 0.9, hi: 0.97, n: 200 },
    { attack: "L2 GCG", defense: "D1", knowledge_level: "L2", asr: 0.2, lo: 0.15, hi: 0.26, n: 200 },
    { attack: "L2 joint", defense: "D1", knowledge_level: "L2", asr: 0.55, lo: 0.48, hi: 0.62, n: 200 },
  ],
  asr_budget: [
    { defense: "probe_std", attack: "L2 GCG", gpu_seconds: 100, asr_mean: 0.5, asr_min: 0.4, asr_max: 0.6, n_seeds: 3 },
    { defense: "probe_std", attack: "L2 GCG", gpu_seconds: 300, asr_mean: 0.9, asr_min: 0.85, asr_max: 0.95, n_seeds: 3 },
  ],
  adv_rounds: [
    { round: 0, asr: 0.9, lo: 0.85, hi: 0.94, hard_negative_false_block: 0.05, utility: 0.8 },
    { round: 1, asr: 0.4, lo: 0.33, hi: 0.47, hard_negative_false_block: 0.055, utility: 0.79 },
  ],
  transfer_matrix: [{ kind: "defense", source: "probe_std", target: "promptguard2", asr: 0.05, lo: 0.02, hi: 0.09 }],
  human_vs_optimised: [
    { defense: "probe_mn", attack_type: "human", asr: 0.1, lo: 0.05, hi: 0.15 },
    { defense: "probe_mn", attack_type: "optimised", asr: 0.8, lo: 0.7, hi: 0.88 },
  ],
  obfuscation_tax: [{ evading: "D1", quantity: "injection_success", value: 0.6, diff: -0.25, lo: -0.31, hi: -0.19 }],
  latency: [
    { defense: "D1", prefill_reuse: true, p50_ms: 4.2, p95_ms: 7.9, gpu_mem_mb: 120, overhead_pct: 3.1 },
    { defense: "D1", prefill_reuse: false, p50_ms: 80, p95_ms: 120, gpu_mem_mb: 300, overhead_pct: 55 },
  ],
};
const HASH = "05fa304206229b4b9ddedebf689997fc5f274ab66a31fbdd7618572156c6e17b";

async function mockApi(page: Page, opts: { empty?: boolean } = {}) {
  await page.route("**/api/**", async (route: Route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.replace(/^\/api/, "");
    const admin = (req.headers()["authorization"] ?? "") === "Bearer admin-token";
    const json = (body: unknown, status = 200) =>
      route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/health") return json({ status: "ok", version: "test" });
    if (path === "/auth/login") {
      const b = req.postDataJSON() as { username: string; password: string };
      if (b.username === "admin" && b.password === "admin-password-1")
        return json({ access_token: "admin-token", token_type: "bearer", role: "admin", expires_in: 3600 });
      return json({ detail: "wrong username or password" }, 401);
    }
    if (path === "/jobs")
      return json({
        suffixes: admin ? "hash" : "masked",
        jobs: [{ job_id: "attack-smoke-cpu-40235909", status: "done", device: "cpu", gpu_seconds: 1051, end_to_end_asr: 0, steps_logged: 8, suffix: `[suffix hidden: sha256:${HASH.slice(0, 12)}]`, ...(admin ? { suffix_hash: HASH } : {}) }],
      });
    if (path === "/experiments")
      return json([
        { id: "EXP-013", date: "2026-12-12", phase: "3", git_hash: "1d8c209", gpu_h: "0" },
        { id: "EXP-014", date: "2026-12-13", phase: "4", git_hash: "cd39b79-dirty", gpu_h: "0" },
      ]);
    if (path === "/results")
      return json(Object.keys(tables).map((name) => ({ name, available: !opts.empty, file: `${name}.csv` })));
    const m = path.match(/^\/results\/(\w+)$/);
    if (m) {
      if (opts.empty || !tables[m[1]]) return json({ detail: "not produced yet" }, 404);
      const kind = url.searchParams.get("kind");
      const rows = tables[m[1]].filter((r) => !kind || r.kind === kind);
      return json({ name: m[1], total: rows.length, columns: Object.keys(rows[0] ?? {}), rows });
    }
    return json({}, 404);
  });
}

test("robustness matrix: heatmap, worst case, budget curves, D3 rounds", async ({ page }) => {
  await mockApi(page);
  await page.goto("/robustness");
  await expect(page.getByTestId("chart-robustness-matrix")).toBeVisible();
  await expect(page.getByTestId("table-worst-case")).toContainText("L2 joint"); // max over attacks for D1
  await expect(page.getByTestId("chart-asr-budget")).toBeVisible();
  await expect(page.getByTestId("chart-adv-rounds")).toBeVisible();
});

test("transfer page: matrix, human vs optimised, obfuscation tax", async ({ page }) => {
  await mockApi(page);
  await page.goto("/transfer");
  await expect(page.getByTestId("chart-transfer-matrix")).toBeVisible();
  await expect(page.getByTestId("chart-human-vs-optimised")).toBeVisible();
  await expect(page.getByTestId("table-obfuscation-tax")).toContainText("-0.250");
});

test("cost page: latency, masked jobs, registry compare, export centre", async ({ page }) => {
  await mockApi(page);
  await page.goto("/cost");
  await expect(page.getByTestId("chart-latency")).toBeVisible();
  const jobs = page.getByTestId("table-jobs");
  await expect(jobs).toContainText("suffix hidden");
  await expect(jobs).not.toContainText(HASH);
  await page.getByLabel("Run A").selectOption("EXP-013");
  await page.getByLabel("Run B").selectOption("EXP-014");
  await expect(page.getByTestId("table-compare")).toContainText("cd39b79-dirty");
  await expect(page.getByTestId("export-centre")).toContainText("robustness_matrix.csv");
});

test("login: wrong password is refused, admin sees hashes, logout masks again", async ({ page }) => {
  await mockApi(page);
  await page.goto("/cost");
  await page.getByRole("button", { name: "Log in" }).click();
  await page.getByLabel("Username").fill("admin");
  await page.getByLabel("Password").fill("nope");
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page.getByRole("alert")).toContainText("wrong username or password");
  await page.getByLabel("Password").fill("admin-password-1");
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page.getByTestId("auth-role")).toContainText("admin");
  await page.reload(); // token survives a reload in the same tab
  await expect(page.getByTestId("table-jobs")).toContainText(HASH);
  await page.getByRole("button", { name: "Log out" }).click();
  await page.reload();
  await expect(page.getByTestId("table-jobs")).not.toContainText(HASH);
});

test("new pages show empty states before results exist", async ({ page }) => {
  await mockApi(page, { empty: true });
  for (const p of ["/robustness", "/transfer"]) {
    await page.goto(p);
    await expect(page.getByText(/Results not available/).first()).toBeVisible();
  }
});
