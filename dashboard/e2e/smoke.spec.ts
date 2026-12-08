import { expect, test } from "@playwright/test";
import { PAGES } from "../src/pages";

for (const page of PAGES) {
  test(`page ${page.n} (${page.title}) renders`, async ({ page: p }) => {
    await p.goto(page.path);
    await expect(p.getByRole("heading", { level: 1 })).toContainText(page.title);
    await expect(p.getByRole("navigation", { name: "Pages" })).toBeVisible();
  });
}

test("global selectors are kept in the URL", async ({ page }) => {
  await page.goto("/shortcut-audit");
  await page.getByLabel("Probe type").selectOption("matched-negative");
  await expect(page).toHaveURL(/probe=matched-negative/);
});

test("theme toggle switches data-theme", async ({ page }) => {
  await page.goto("/");
  const before = await page.locator("html").getAttribute("data-theme");
  await page.getByRole("button", { name: "Toggle theme" }).click();
  await expect(page.locator("html")).not.toHaveAttribute("data-theme", before ?? "");
});
