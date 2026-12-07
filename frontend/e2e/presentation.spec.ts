import { expect, test } from "@playwright/test";

test("main presentation pages open and remain navigable", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /before you trust it/i })).toBeVisible();
  await expect(page.getByText("98.3%")).toBeVisible();
  await expect(page.getByText("94.1%")).toBeVisible();
  await expect(page.getByText("57.7%")).toBeVisible();
  await page.screenshot({ path: "../../../Screenshots/UI/home-desktop.png", fullPage: true });
  await page.getByLabel("Main navigation").getByRole("link", { name: "Insights", exact: true }).click();
  await expect(page.getByRole("heading", { name: /what the tests show/i })).toBeVisible();
  await expect(page.locator(".performance-row")).toHaveCount(4);
  await expect(page.locator(".recharts-line-dot").first()).toBeVisible();
  await expect(page.locator(".recharts-line path").first()).toHaveAttribute("d", /M/);
  await page.screenshot({ path: "../../../Screenshots/UI/insights-desktop.png", fullPage: true });
  await page.getByLabel("Main navigation").getByRole("link", { name: "How", exact: true }).click();
  await expect(page.getByRole("heading", { name: /many signals, one view/i })).toBeVisible();
  await page.screenshot({ path: "../../../Screenshots/UI/methodology-desktop.png", fullPage: true });
  await page.getByLabel("Main navigation").getByRole("link", { name: "Check", exact: true }).click();
  await expect(page.getByRole("heading", { name: /what are we checking/i })).toBeVisible();
  await page.screenshot({ path: "../../../Screenshots/UI/analyze-desktop.png", fullPage: true });
  await page.getByLabel("Main navigation").getByRole("link", { name: "Saved", exact: true }).click();
  await expect(page.getByRole("heading", { name: /your saved checks/i })).toBeVisible();
  await page.screenshot({ path: "../../../Screenshots/UI/history-desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.screenshot({ path: "../../../Screenshots/UI/home-mobile.png", fullPage: true });
});

test("a live message analysis produces a result card", async ({ page }) => {
  await page.goto("/analyze?mode=text");
  await page.getByPlaceholder("Paste text here").fill("Your account will be suspended. Send your OTP now to verify.");
  await page.getByRole("button", { name: "Run check" }).click();
  await expect(page.getByRole("heading", { name: /review the signals/i })).toBeVisible({ timeout: 120_000 });
  await expect(page.getByRole("img", { name: /risk score/i })).toBeVisible();
  await expect(page.getByRole("heading", { name: /what to do/i })).toBeVisible();
  await page.screenshot({ path: "../../../Screenshots/UI/results-desktop.png", fullPage: true });

  const primary = page.getByRole("button", { name: /download pdf/i });
  await primary.hover();
  await expect(primary).toHaveCSS("background-color", "rgb(31, 77, 58)");
  const download = page.waitForEvent("download");
  await primary.click();
  await download;
  await page.getByRole("button", { name: /copy summary/i }).click();
  await expect(page.getByRole("status")).toContainText(/summary copied|clipboard unavailable/i);
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByRole("status")).toContainText(/saved/i);
  await page.getByLabel("Main navigation").getByRole("link", { name: "Saved", exact: true }).click();
  await expect(page.getByRole("heading", { name: /your saved checks/i })).toBeVisible();
  const record = page.getByRole("button", { name: "Delete", exact: true });
  await expect(record).toBeVisible();
  await record.click();
  await expect(page.getByText(/nothing saved yet/i)).toBeVisible();
});

test("all analysis mode controls validate", async ({ page }) => {
  await page.goto("/analyze");
  const modes = [
    ["Everything", /add at least one item/i],
    ["Image", /choose an image/i],
    ["Screenshot", /choose an image/i],
    ["Message", /add some text/i],
    ["Email", /add some text/i],
    ["URL", /enter a url/i],
  ] as const;
  const modeTabs = page.locator(".mode-rail");
  for (const [name, expected] of modes) {
    const mode = modeTabs.getByRole("button", { name: new RegExp(name, "i") });
    await mode.click();
    await expect(mode).toHaveAttribute("aria-pressed", "true");
    await page.getByRole("button", { name: /run check/i }).click();
    await expect(page.getByRole("alert")).toContainText(expected);
    if (name === "URL") {
      await page.locator(".field input").fill("javascript:alert(1)");
      await page.getByRole("button", { name: /run check/i }).click();
      await expect(page.getByRole("alert")).toContainText(/valid http or https url/i);
    }
  }
  await expect(page.getByRole("link", { name: "Run a check" })).toBeVisible();
});

test("upload validation, preview and dropzone hover work", async ({ page }) => {
  await page.goto("/analyze?mode=image");
  const upload = page.locator('input[type="file"]');
  await upload.setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not an image") });
  await expect(page.getByRole("alert")).toContainText(/choose a png, jpeg, webp or gif image/i);
  await upload.setInputFiles("../../../Screenshots/Input_Samples/synthetic-product.png");
  await expect(page.getByAltText("Selected image preview")).toBeVisible();
  const dropzone = page.locator(".dropzone");
  await dropzone.hover();
  await expect(dropzone).toBeVisible();
});

test("all six home cards open their matching input mode", async ({ page }) => {
  const cards = [
    ["image", "Image"], ["screenshot", "Screenshot"],
    ["text", "Message"], ["email", "Email"],
    ["url", "URL"], ["combined", "Everything"],
  ] as const;
  for (const [modeKey, modeName] of cards) {
    await page.goto("/");
    await page.locator(`a[href="/analyze?mode=${modeKey}"]`).click();
    await expect(page.locator(".mode-rail").getByRole("button", { name: new RegExp(modeName, "i") })).toHaveAttribute("aria-pressed", "true");
  }
});

test("primary check button opens the analyzer and empty input is explained", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Run a check" }).click();
  await expect(page.getByRole("heading", { name: /what are we checking/i })).toBeVisible();
  await page.getByRole("button", { name: "Message", exact: true }).click();
  await page.getByRole("button", { name: "Run check" }).click();
  await expect(page.getByRole("alert")).toContainText(/add some text/i);
});

test("keyboard navigation exposes a visible focus indicator", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  const brand = page.locator(".brand").first();
  await expect(brand).toBeFocused();
  await expect(brand).toHaveCSS("outline-style", "solid");
  await expect(brand).toHaveCSS("outline-style", "solid");
});

test("unknown paths show a recovery link", async ({ page }) => {
  await page.goto("/unknown-path");
  await expect(page.getByRole("heading", { name: /page not found/i })).toBeVisible();
  await page.getByRole("link", { name: /back home/i }).click();
  await expect(page.getByRole("heading", { name: /before you trust it/i })).toBeVisible();
});
