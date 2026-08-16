// frontend/src/pages/pages.test.tsx
//
// Page-level smoke tests in forced demo mode: each page renders fully populated
// with no crash, and the controls the audit flagged as dead/misleading now
// behave correctly.
import { describe, it, expect, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import { Dashboard } from "./Dashboard";
import { Backtest } from "./Backtest";
import { ArenaPage } from "./ArenaPage";
import { Settings } from "./Settings";
import { setDemoMode } from "../api/demo";

beforeEach(() => {
  window.localStorage.clear();
  setDemoMode("on");
});

describe("Dashboard", () => {
  it("renders KPIs and a populated risk table in demo mode", async () => {
    render(<Dashboard />);
    expect(screen.getByText("Drawdown")).toBeInTheDocument();
    expect(screen.getByText(/Sharpe ·/)).toBeInTheDocument();
    expect(screen.getByText("API Latency")).toBeInTheDocument();
    // demo portfolio book renders real tickers
    expect(await screen.findByText("SPY")).toBeInTheDocument();
  });
});

describe("Backtest", () => {
  it("lists completed demo runs and shows an equity curve", async () => {
    render(<Backtest />);
    expect(screen.getByText("Backtest")).toBeInTheDocument();
    expect(await screen.findByText("bt_spy_momentum")).toBeInTheDocument();
    // progress markers are non-interactive status indicators (not buttons)
    expect(screen.queryByRole("button", { name: /^Strategy$/i })).toBeNull();
  });
});

describe("ArenaPage", () => {
  it("renders the transport with a distinct MAX speed and honest view-pause", () => {
    render(<ArenaPage />);
    expect(screen.getByRole("button", { name: /START/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "MAX" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /RESUME VIEW|HOLD VIEW/ })).toBeInTheDocument();
  });
});

describe("Settings", () => {
  it("exposes a working demo-data toggle and accurate API-key copy", () => {
    render(<Settings />);
    expect(screen.getByText("Demo data")).toBeInTheDocument();
    expect(screen.getByText(/Takes effect immediately/i)).toBeInTheDocument();
    // switching to "Never" persists the preference
    fireEvent.click(screen.getByRole("button", { name: "Never" }));
    expect(window.localStorage.getItem("lumina:demoMode")).toBe("off");
  });
});
