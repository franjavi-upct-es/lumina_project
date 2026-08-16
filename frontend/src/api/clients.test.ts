// frontend/src/api/clients.test.ts
//
// Verifies every REST client degrades to demo data when the backend is
// unreachable, and that a genuine HTTP error (auth) is NOT masked by demo data.
import { describe, it, expect, beforeEach, vi, type Mock } from "vitest";

// Mock the axios layer so no real network calls happen. agent.ts touches
// withWsToken/wsBase at import time, so those must be provided too.
vi.mock("./client", () => ({
  apiClient: { get: vi.fn(), post: vi.fn() },
  withWsToken: (u: string) => u,
  wsBase: () => "ws://localhost:8000",
  getApiKey: () => "",
}));

import { apiClient } from "./client";
import { agentApi } from "./agent";
import { portfolioApi } from "./portfolio";
import { riskApi } from "./risk";
import { monitoringApi } from "./monitoring";
import { backtestApi } from "./backtest";
import { getArenaRun, getDecisions, listArenaRuns } from "./arena";
import { DEMO_ARENA_RUN_ID } from "./demo/dataset";
import { useConnectionStore } from "../store/connectionSlice";

const networkError = () => Object.assign(new Error("Network Error"), { isAxiosError: true });
const authError = () => Object.assign(new Error("Unauthorized"), { isAxiosError: true, response: { status: 401 } });

const mockGet = apiClient.get as unknown as Mock;
const mockPost = apiClient.post as unknown as Mock;

beforeEach(() => {
  window.localStorage.clear();
  useConnectionStore.setState({ demoActive: false, demoReason: null });
  mockGet.mockReset().mockRejectedValue(networkError());
  mockPost.mockReset().mockRejectedValue(networkError());
});

describe("REST clients fall back to demo data when offline", () => {
  it("portfolio + history", async () => {
    const p = await portfolioApi.getPortfolio();
    expect(p.positions.length).toBeGreaterThan(0);
    const h = await portfolioApi.getHistory("90D");
    expect(h.history.length).toBeGreaterThan(2);
    expect(useConnectionStore.getState().demoActive).toBe(true);
  });

  it("agent status + history", async () => {
    expect((await agentApi.getStatus()).has_action).toBe(true);
    expect((await agentApi.getHistory(5)).length).toBe(5);
  });

  it("risk kill-switch get + set", async () => {
    expect((await riskApi.getKillSwitch()).state).toBe("NORMAL");
    expect((await riskApi.setKillSwitch("CLOSE_ONLY")).state).toBe("CLOSE_ONLY");
  });

  it("monitoring health", async () => {
    expect((await monitoringApi.getHealth()).status).toMatch(/ok|degraded|down/);
  });

  it("backtest runs + result", async () => {
    const runs = await backtestApi.getRuns();
    expect(runs.length).toBeGreaterThan(0);
    expect((await backtestApi.getResult(runs[0].run_id)).status).toBe("completed");
  });

  it("arena run + decisions", async () => {
    expect((await getArenaRun(DEMO_ARENA_RUN_ID)).status).toBe("COMPLETED");
    expect((await getDecisions(DEMO_ARENA_RUN_ID)).length).toBeGreaterThan(0);
    expect((await listArenaRuns()).length).toBeGreaterThan(0);
  });
});

describe("REST clients surface real backend errors (no masking)", () => {
  it("rethrows a 401 instead of returning demo data", async () => {
    mockGet.mockReset().mockRejectedValue(authError());
    await expect(portfolioApi.getPortfolio()).rejects.toBeTruthy();
  });

  it("returns real data when the backend answers", async () => {
    mockGet.mockReset().mockResolvedValue({
      data: { state: "LIQUIDATE_ALL", set_at: new Date().toISOString() },
    });
    expect((await riskApi.getKillSwitch()).state).toBe("LIQUIDATE_ALL");
    expect(useConnectionStore.getState().demoActive).toBe(false);
  });
});
