// frontend/src/api/backtest.ts
import { apiClient } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import type { BacktestRequest, BacktestResult } from "../types/backtest.types";

function demoRunId(req: BacktestRequest): string {
  return `bt_${req.tickers.join("-").toLowerCase()}_${String(req.start).slice(0, 10)}`;
}

export const backtestApi = {
  run: (req: BacktestRequest) =>
    withDemo(
      () => apiClient.post<BacktestResult>("/api/backtest/run", req).then((r) => r.data),
      () => demo.runBacktest(demoRunId(req)),
    ),
  getResult: (runId: string) =>
    withDemo(
      () => apiClient.get<BacktestResult>(`/api/backtest/results/${runId}`).then((r) => r.data),
      () => demo.backtestResult(runId),
    ),
  getRuns: () =>
    withDemo(
      () => apiClient.get<BacktestResult[]>(`/api/backtest/runs`).then((r) => r.data),
      () => demo.backtestRuns(),
      { isEmpty: (r) => r.length === 0 },
    ),
};
