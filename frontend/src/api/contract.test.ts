// frontend/src/api/contract.test.ts
//
// Offline API-contract guard: every REST endpoint the frontend calls must
// exist (with the right method) in the committed OpenAPI schema. This catches
// drift between the client and backend without a running server — including
// the `/arena` vs `/api` prefix asymmetry. WebSocket routes aren't part of
// OpenAPI, so they're asserted structurally via their client URL constants.
import { describe, it, expect } from "vitest";

import openapi from "../../openapi.json";
import { AGENT_STREAM_URL } from "./agent";

interface OpenApi {
  paths: Record<string, Record<string, unknown>>;
}
const spec = openapi as unknown as OpenApi;

// (method, path-template) pairs used across src/api/*.ts.
const ENDPOINTS: Array<[string, string]> = [
  ["get", "/api/agent/status"],
  ["get", "/api/agent/history"],
  ["get", "/api/portfolio"],
  ["get", "/api/portfolio/history"],
  ["get", "/api/risk/kill-switch"],
  ["post", "/api/risk/kill-switch"],
  ["get", "/api/monitoring/health"],
  ["post", "/api/backtest/run"],
  ["get", "/api/backtest/runs"],
  ["get", "/api/backtest/results/{run_id}"],
  ["get", "/api/data/ohlcv/{ticker}"],
  ["get", "/api/data/embedding/{kind}/{ticker}"],
  ["post", "/arena/run"],
  ["get", "/arena/runs"],
  ["get", "/arena/runs/{run_id}"],
  ["get", "/arena/runs/{run_id}/decisions"],
  ["get", "/arena/runs/{run_id}/divergences"],
  ["get", "/arena/runs/{run_id}/explanations"],
  ["get", "/arena/runs/{run_id}/pairs"],
  ["get", "/arena/runs/{run_id}/summary"],
  ["post", "/arena/runs/{run_id}/cancel"],
];

describe("frontend ↔ backend API contract", () => {
  it.each(ENDPOINTS)("%s %s exists in the OpenAPI schema", (method, path) => {
    const entry = spec.paths[path];
    expect(entry, `missing path ${path}`).toBeTruthy();
    expect(entry[method], `missing ${method.toUpperCase()} on ${path}`).toBeTruthy();
  });

  it("does not call any /api/v1-prefixed path (no global prefix)", () => {
    expect(Object.keys(spec.paths).some((p) => p.startsWith("/api/v1"))).toBe(false);
  });

  it("agent stream WebSocket URL targets the documented route", () => {
    expect(AGENT_STREAM_URL).toContain("/api/agent/stream");
  });
});
