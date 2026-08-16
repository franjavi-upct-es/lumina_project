// frontend/src/api/risk.ts
import { apiClient, type RequestOpts } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import type { KillSwitchResponse, KillSwitchState } from "../types/risk.types";

export const riskApi = {
  getKillSwitch: (opts?: RequestOpts) =>
    withDemo(
      () => apiClient.get<KillSwitchResponse>("/api/risk/kill-switch", opts).then((r) => r.data),
      () => demo.killSwitch(),
    ),
  setKillSwitch: (state: KillSwitchState, reason = "") =>
    withDemo(
      () =>
        apiClient
          .post<KillSwitchResponse>("/api/risk/kill-switch", { state, reason })
          .then((r) => r.data),
      () => demo.setKillSwitch(state),
    ),
};
