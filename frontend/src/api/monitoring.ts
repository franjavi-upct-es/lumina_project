// frontend/src/api/monitoring.ts
//
// REST helper for monitoring endpoints. The /metrics endpoint is
// intentionally NOT exposed here — it returns Prometheus text format
// and is consumed by a scraper, not the dashboard.

import { apiClient, type RequestOpts } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import type { HealthResponse } from "../types/monitoring.types";

export const monitoringApi = {
  getHealth: (opts?: RequestOpts) =>
    withDemo(
      () => apiClient.get<HealthResponse>("/api/monitoring/health", opts).then((r) => r.data),
      () => demo.health(demo.currentKillSwitch()),
    ),
};
