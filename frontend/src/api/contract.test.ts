// frontend/src/api/contract.test.ts
//
// Offline API-contract guard: every REST endpoint the frontend calls must
// exist (with the right method) in the committed generated OpenAPI types. This
// catches drift without requiring the ignored intermediate `openapi.json` in
// a clean checkout. WebSocket routes aren't part of OpenAPI, so they're
// asserted structurally via their client URL constants.
import { describe, it, expect } from "vitest";

import type { paths } from "../types/api.generated";
import { AGENT_STREAM_URL } from "./agent";

type HttpMethod = "get" | "put" | "post" | "delete" | "patch";
type ApiPath = keyof paths & string;
type SupportedMethod<Path extends ApiPath> = {
  [Method in HttpMethod]: Method extends keyof paths[Path]
    ? NonNullable<paths[Path][Method]> extends never
      ? never
      : Method
    : never;
}[HttpMethod];
type ContractEndpoint = {
  [Path in ApiPath]: readonly [SupportedMethod<Path>, Path];
}[ApiPath];

// (method, path-template) pairs used across src/api/*.ts.
const ENDPOINTS = [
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
] as const satisfies readonly ContractEndpoint[];

describe("frontend ↔ backend API contract", () => {
  it.each(ENDPOINTS)("%s %s exists in the generated contract", (method, path) => {
    // `satisfies ContractEndpoint[]` above is the assertion. Reaching this
    // test means the TypeScript check accepted both the path and method.
    expect(method).toMatch(/^(get|put|post|delete|patch)$/);
    expect(path).toMatch(/^\//);
  });

  it("does not call any /api/v1-prefixed path (no global prefix)", () => {
    expect(ENDPOINTS.some(([, path]) => path.startsWith("/api/v1"))).toBe(false);
  });

  it("agent stream WebSocket URL targets the documented route", () => {
    expect(AGENT_STREAM_URL).toContain("/api/agent/stream");
  });
});
