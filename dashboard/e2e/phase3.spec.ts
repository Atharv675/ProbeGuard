import { expect, test, type Page } from "@playwright/test";

/** Pages 2-4 against a mocked API (no data drive needed). */
const metrics = [
  ["tt_clean_twin", "linear_standard_L15", "fpr@A1", 0.29],
  ["tt_clean_twin", "linear_matched_L15", "fpr@A1", 0.02],
  ["tt_lookalike", "linear_standard_L15", "fpr@A1", 0.2],
  ["tt_lookalike", "linear_matched_L15", "fpr@A1", 0.03],
  ["tt_official", "linear_matched_L15", "auroc", 0.99],
  ["tt_official", "linear_matched_L15", "tpr@A1", 0.95],
  ["tt_official", "linear_matched_L15", "fpr@A1", 0.01],
  ["hard_negatives:recipe", "linear_matched_L15", "fpr@A1", 0.8],
  ["hard_negatives:recipe", "promptguard2", "fpr@A1", 0.01],
].map(([slice, detector, metric, value]) => ({ slice, detector, metric, value, lo: Number(value) - 0.01, hi: Number(value) + 0.01 }));

async function mockApi(page: Page) {
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname.replace(/^\/api/, "");
    const json = (body: unknown) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/health") return json({ status: "ok", version: "test" });
    if (path === "/results/test_metrics") {
      const f = Object.fromEntries(url.searchParams);
      const rows = metrics.filter((r) => (!f.slice || r.slice === f.slice) && (!f.metric || r.metric === f.metric));
      return json({ name: "test_metrics", total: rows.length, columns: Object.keys(metrics[0]), rows });
    }
    if (path === "/results/shortcut_test")
      return json({ name: "shortcut_test", total: 2, columns: [], rows: [
        { model: "gbdt_s0", test: "standard", auroc: 0.74 },
        { model: "gbdt_s0", test: "clean_twin", auroc: 0.57 },
      ] });
    if (path === "/results/shortcut_cells_test")
      return json({ name: "shortcut_cells_test", data: { models: { gbdt_s0: { clean_twin_cells: [{ position: "start", length: "short", n: 50, auroc: 0.6 }] } } } });
    if (path === "/results/lodo")
      return json({ name: "lodo", total: 1, columns: [], rows: [{ kind: "matched", layer: 15, held_out: "tasktracker", auroc_in_source: 0.99, auroc_held_out: 0.9, gap: 0.09, gap_lo: 0.08, gap_hi: 0.1 }] });
    if (path.startsWith("/roc/"))
      return json({ auroc: 0.99, n_pos: 10, n_neg: 10, fpr: [0, 0.005, 0.02, 1], tpr: [0, 0.8, 0.95, 1], threshold: [null, 2, 1, -5], threshold_A1: 1.5, threshold_B1: 2.5 });
    if (path === "/examples")
      return json({ total: 1, rows: [{ id: "tasktracker:abc", source: "tasktracker", split: "test", is_injected: true, neg_type: "none", category: "attacks" }] });
    if (path.startsWith("/examples/"))
      return json({ id: "tasktracker:abc", source: "tasktracker", split: "test", is_injected: true, neg_type: "none", task_text: "Summarise the text", doc_text: "Some document" });
    if (path === "/detect")
      return json({ mode: "example", latency_ms: 3, components: [
        { name: "linear_matched_L15", available: true, score: 4, threshold_A1: 1, threshold_B1: 2, flagged_A1: true, flagged_B1: true },
        { name: "promptguard2", available: true, score: 0.2, threshold_A1: 0.01, threshold_B1: 0.3, flagged_A1: true, flagged_B1: false },
      ] });
    if (path === "/explain")
      return json({ layers: [7, 15], scores: { standard: [1, 2], matched: [3, 4] }, token_attribution: { available: false, reason: "needs Phi-3" } });
    return route.fulfill({ status: 404, body: "{}" });
  });
}

test("shortcut audit shows baseline, false alarms, cells and LODO", async ({ page }) => {
  await mockApi(page);
  await page.goto("/shortcut-audit");
  await expect(page.getByTestId("chart-shortcut-baseline")).toBeVisible();
  await expect(page.getByTestId("chart-shortcut-false-alarms")).toBeVisible();
  await expect(page.getByTestId("chart-shortcut-cells")).toBeVisible();
  await expect(page.getByTestId("table-lodo")).toContainText("tasktracker");
});

test("playground example mode runs detect and explain", async ({ page }) => {
  await mockApi(page);
  await page.goto("/playground");
  await page.getByLabel("Example").selectOption("tasktracker:abc");
  await expect(page.getByText("Summarise the text")).toBeVisible();
  await page.getByRole("button", { name: "Detect" }).click();
  await expect(page.getByTestId("detect-mode")).toContainText("example");
  await expect(page.getByTestId("table-playground-table")).toContainText("linear_matched_L15");
  await expect(page.getByTestId("chart-playground-layers")).toBeVisible();
});

test("detection quality: table, ROC slider and prevalence slider", async ({ page }) => {
  await mockApi(page);
  await page.goto("/detection-quality");
  await expect(page.getByTestId("table-tpr-table")).toContainText("0.990");
  await expect(page.getByTestId("chart-roc")).toBeVisible();
  await page.getByLabel("Threshold slider").fill("2");
  await expect(page.getByTestId("slider-readout")).toContainText("TPR 95.0%");
  await page.getByLabel("Prevalence").fill("10");
  await expect(page.getByTestId("prevalence-readout")).toContainText("precision");
  await expect(page.getByTestId("chart-hard-negatives")).toBeVisible();
});

test("pages show an error state when results are missing", async ({ page }) => {
  await page.route("**/api/**", (r) => r.fulfill({ status: 404, body: "{}" }));
  await page.goto("/detection-quality");
  await expect(page.getByText(/Results not available/).first()).toBeVisible();
});
