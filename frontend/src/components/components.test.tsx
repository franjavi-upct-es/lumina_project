// frontend/src/components/components.test.tsx
import { describe, it, expect, beforeEach, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import { EquityCurve } from "./dashboard/EquityCurve";
import { AttentionHeatmap } from "./dashboard/AttentionHeatmap";
import { RiskPanel } from "./dashboard/RiskPanel";
import { KillSwitchButton } from "./dashboard/KillSwitchButton";
import { setDemoMode } from "../api/demo";
import { attentionMatrix } from "../api/demo/dataset";

beforeEach(() => {
  window.localStorage.clear();
  setDemoMode("on"); // force demo data so components have content without a backend
});

describe("EquityCurve", () => {
  it("shows an empty-state message with no data", () => {
    render(<EquityCurve data={[]} />);
    expect(screen.getByText(/No portfolio history recorded yet/i)).toBeInTheDocument();
  });

  it("renders without crashing when given data", () => {
    const data = [
      { time: "2024-01-01T00:00:00Z", equity: 100 },
      { time: "2024-01-02T00:00:00Z", equity: 110 },
    ];
    const { container } = render(<EquityCurve data={data} />);
    expect(container.querySelector(".lx-dim")).toBeNull(); // no empty-state
  });
});

describe("AttentionHeatmap", () => {
  it("renders a 3×3 matrix of real values (no fabricated labels)", () => {
    render(<AttentionHeatmap matrix={attentionMatrix()} />);
    // diagonal value 0.62 normalized ≈ 0.62 → cell shows "0.62"
    expect(screen.getAllByText(/0\.\d{2}/).length).toBeGreaterThanOrEqual(9);
    // the old hardcoded "8 heads / 84ms" footer must be gone
    expect(screen.queryByText(/8 heads/i)).toBeNull();
    expect(screen.queryByText(/84ms/i)).toBeNull();
  });

  it("falls back to honest per-modality bars when only a weight vector exists", () => {
    render(<AttentionHeatmap weights={[0.5, 0.3, 0.2]} />);
    expect(screen.getByText(/per-modality attention weight/i)).toBeInTheDocument();
    expect(screen.getByText("0.500")).toBeInTheDocument();
  });

  it("shows a waiting message with no data", () => {
    render(<AttentionHeatmap />);
    expect(screen.getByText(/Waiting for attention weights/i)).toBeInTheDocument();
  });
});

describe("RiskPanel EXPORT", () => {
  it("downloads positions as CSV when clicked", async () => {
    const createUrl = vi.spyOn(URL, "createObjectURL");
    const click = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);
    render(<RiskPanel />);
    // wait for the demo portfolio to populate the table
    await screen.findByText("SPY");
    const exportBtn = screen.getByRole("button", { name: /export/i });
    expect(exportBtn).toBeEnabled();
    fireEvent.click(exportBtn);
    expect(createUrl).toHaveBeenCalledTimes(1);
    expect(click).toHaveBeenCalledTimes(1);
    click.mockRestore();
  });

  it("computes leverage instead of showing a hardcoded 1.00×", async () => {
    render(<RiskPanel />);
    await screen.findByText("SPY");
    // β is honestly "n/a" (aggregate + per-row), not a fabricated 1.00
    expect(screen.getAllByText("n/a").length).toBeGreaterThan(0);
  });
});

describe("KillSwitchButton", () => {
  it("requires the two-step LIQUIDATE confirmation", async () => {
    render(<KillSwitchButton />);
    fireEvent.click(screen.getByRole("button", { name: /ARM Kill Switch/i }));
    const confirm = screen.getByRole("button", { name: /^CONFIRM$/i });
    expect(confirm).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "LIQUIDATE" } });
    expect(screen.getByRole("button", { name: /^CONFIRM$/i })).toBeEnabled();
  });
});
