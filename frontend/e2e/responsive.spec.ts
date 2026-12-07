import { expect, test } from "@playwright/test";

const viewports = [
  { name: "1920x1080", width: 1920, height: 1080 },
  { name: "1366x768", width: 1366, height: 768 },
  { name: "390x844", width: 390, height: 844 },
];
const pages = [
  ["home", "/"],
  ["analyze", "/analyze"],
  ["results", "/results"],
  ["insights", "/insights"],
  ["methodology", "/about"],
  ["history", "/history"],
  ["not-found", "/missing-task-9-page"],
];

test("all primary screens fit three presentation and mobile viewports", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const viewport of viewports) {
    await page.setViewportSize({ width: viewport.width, height: viewport.height });
    for (const [name, route] of pages) {
      await page.goto(route);
      await page.locator("body").waitFor();
      await expect(page.locator("body")).toBeVisible();
      if (route === "/") {
        await expect(page.getByText("98.3%", { exact: true })).toBeVisible({ timeout: 5000 });
        await expect(page.getByText("94.1%", { exact: true })).toBeVisible({ timeout: 5000 });
        await expect(page.getByText("57.7%", { exact: true })).toBeVisible({ timeout: 5000 });
      }
      const dimensions = await page.evaluate(() => ({
        documentWidth: document.documentElement.scrollWidth,
        viewportWidth: window.innerWidth,
      }));
      expect(dimensions.documentWidth, `${route} horizontal overflow at ${viewport.name}`).toBeLessThanOrEqual(dimensions.viewportWidth);
      await page.screenshot({
        path: `../../../Screenshots/QA/${viewport.name}-${name}.png`,
        fullPage: true,
      });
    }
  }
});
