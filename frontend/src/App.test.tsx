import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrowserRouter } from "react-router-dom";
import { App } from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe("presentation site", () => {
  it("shows the home hero and the six input choices", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      return url.includes("research_metrics") ? new Response("{}") : new Response(JSON.stringify({ models: {} }));
    }));
    render(<BrowserRouter><App /></BrowserRouter>);
    expect(screen.getByRole("heading", { name: /before you trust it/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Run a check" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /message/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /everything/i })).toBeInTheDocument();
  });

  it("contains a component rendering failure", () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    function BrokenView(): React.JSX.Element {
      throw new Error("synthetic render failure");
    }
    render(<BrowserRouter><ErrorBoundary><BrokenView /></ErrorBoundary></BrowserRouter>);
    expect(screen.getByRole("alert")).toHaveTextContent(/this page could not be displayed/i);
    expect(screen.getByRole("button", { name: /return home/i })).toBeInTheDocument();
  });
});
