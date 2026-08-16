// frontend/src/api/demo/dataset.test.ts
import { describe, it, expect } from "vitest";
import {
  agentHistory,
  agentStatus,
  arenaDecisions,
  arenaDivergences,
  arenaPairs,
  arenaRun,
  arenaSummary,
  attentionMatrix,
  backtestRuns,
  health,
  ohlcv,
  portfolio,
  portfolioHistory,
  DEMO_ARENA_RUN_ID,
} from "./dataset";

const approx = (a: number, b: number, eps = 1e-2) => Math.abs(a - b) <= eps;

describe("demo dataset — narrative invariants", () => {
  it("portfolio is a believable multi-asset book", () => {
    const p = portfolio();
    expect(p.equity).toBeGreaterThan(1_000_000); // decades of compounding
    expect(p.positions.length).toBeGreaterThanOrEqual(6);
    expect(p.drawdown_pct).toBeGreaterThanOrEqual(0);
    expect(p.drawdown_pct).toBeLessThanOrEqual(1);
    expect(p.peak_equity).toBeGreaterThanOrEqual(p.equity);
    expect(p.cash).toBeGreaterThan(0);
  });

  it("equity history spans 1972 → today and lands at the current equity", () => {
    const all = portfolioHistory("ALL").history;
    expect(all.length).toBeGreaterThan(100);
    expect(new Date(all[0].time).getUTCFullYear()).toBe(1972);
    const lastYear = new Date(all[all.length - 1].time).getUTCFullYear();
    expect(lastYear).toBe(new Date().getUTCFullYear());
    // ALL ends exactly at the canonical current equity.
    expect(approx(all[all.length - 1].equity, portfolio().equity, 1)).toBe(true);
  });

  it.each(["1D", "7D", "30D", "90D", "YTD", "ALL"])("range %s returns a usable series", (range) => {
    const h = portfolioHistory(range).history;
    expect(h.length).toBeGreaterThanOrEqual(2);
    expect(h.every((p) => Number.isFinite(p.equity) && p.equity > 0)).toBe(true);
    // monotonic, increasing timestamps
    for (let i = 1; i < h.length; i += 1) {
      expect(Date.parse(h[i].time)).toBeGreaterThan(Date.parse(h[i - 1].time));
    }
  });

  it("attention matrix is 3×3 row-stochastic", () => {
    const m = attentionMatrix();
    expect(m).toHaveLength(3);
    for (const row of m) {
      expect(row).toHaveLength(3);
      expect(approx(row.reduce((a, b) => a + b, 0), 1)).toBe(true);
    }
  });

  it("agent status is a confident, ungated trained-model snapshot", () => {
    const s = agentStatus();
    expect(s.has_action).toBe(true);
    expect(s.uncertainty).toBeLessThan(0.85); // below the veto gate
    expect(s.attention_weights).toHaveLength(3);
    expect(approx(s.attention_weights!.reduce((a, b) => a + b, 0), 1)).toBe(true);
    expect(s.attention_matrix).toHaveLength(3);
  });

  it("agent history respects the limit", () => {
    expect(agentHistory(10)).toHaveLength(10);
    expect(agentHistory(1000).length).toBeLessThanOrEqual(60);
  });

  it("backtests are completed and carry an equity curve", () => {
    const runs = backtestRuns();
    expect(runs.length).toBeGreaterThanOrEqual(3);
    for (const r of runs) {
      expect(r.status).toBe("completed");
      expect(typeof r.sharpe).toBe("number");
      expect(r.equity_curve!.length).toBeGreaterThanOrEqual(2);
    }
  });

  it("arena run is complete with decisions, divergences, pairs and a summary", () => {
    const run = arenaRun();
    expect(run.run_id).toBe(DEMO_ARENA_RUN_ID);
    expect(run.status).toBe("COMPLETED");
    const decisions = arenaDecisions(DEMO_ARENA_RUN_ID);
    expect(decisions.length).toBe(run.n_trajectories * 60);
    expect(arenaDivergences(DEMO_ARENA_RUN_ID).length).toBeGreaterThan(0);
    expect(arenaPairs(DEMO_ARENA_RUN_ID).length).toBeGreaterThan(0);
    expect(arenaSummary(DEMO_ARENA_RUN_ID).narrative.length).toBeGreaterThan(40);
  });

  it("arena decisions can be filtered by trajectory", () => {
    const t2 = arenaDecisions(DEMO_ARENA_RUN_ID, 2);
    expect(t2.every((d) => d.trajectory_id === 2)).toBe(true);
  });

  it("ohlcv honors the requested window", () => {
    const bars = ohlcv("AAPL", "2024-01-01", "2024-02-01");
    expect(bars.length).toBeGreaterThan(20);
    expect(bars.every((b) => b.high >= b.low)).toBe(true);
  });

  it("health reflects the kill-switch state", () => {
    expect(health("NORMAL").status).toBe("ok");
    expect(health("CLOSE_ONLY").status).toBe("degraded");
    expect(health("LIQUIDATE_ALL").status).toBe("down");
  });

  it("is deterministic across calls", () => {
    expect(portfolio()).toEqual(portfolio());
    expect(portfolioHistory("90D")).toEqual(portfolioHistory("90D"));
    expect(arenaDivergences(DEMO_ARENA_RUN_ID)).toEqual(arenaDivergences(DEMO_ARENA_RUN_ID));
  });
});
