// frontend/src/api/data.ts
import { apiClient } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import type { OHLCV } from "../types/market.types";

export const dataApi = {
  getOhlcv: (ticker: string, start: string, end: string) =>
    withDemo(
      () =>
        apiClient
          .get<OHLCV[]>(`/api/data/ohlcv/${ticker}`, { params: { start, end } })
          .then((r) => r.data),
      () => demo.ohlcv(ticker, start, end),
      { isEmpty: (o) => o.length === 0 },
    ),
  getEmbedding: (kind: "price" | "semantic" | "graph", ticker: string) =>
    withDemo(
      () =>
        apiClient
          .get<{ ticker: string; kind: string; vector: number[] | null }>(
            `/api/data/embedding/${kind}/${ticker}`,
          )
          .then((r) => r.data),
      () => ({ ticker, kind, vector: null }),
    ),
};
