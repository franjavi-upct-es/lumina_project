// frontend/src/api/portfolio.ts
import { apiClient, type RequestOpts } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import type { Portfolio, PortfolioHistoryResponse } from "../types/market.types";

export const portfolioApi = {
  getPortfolio: (opts?: RequestOpts) =>
    withDemo(
      () => apiClient.get<Portfolio>("/api/portfolio", opts).then((r) => r.data),
      () => demo.portfolio(),
      // A fresh paper broker reports a flat cash-only account with no
      // positions — fall back to the narrative book so RiskPanel isn't blank.
      { isEmpty: (p) => p.positions.length === 0 },
    ),
  getHistory: (range: string, opts?: RequestOpts) =>
    withDemo(
      () =>
        apiClient
          .get<PortfolioHistoryResponse>("/api/portfolio/history", { params: { range }, ...opts })
          .then((r) => r.data),
      () => demo.portfolioHistory(range),
      { isEmpty: (h) => h.history.length < 2 },
    ),
};
