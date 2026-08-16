// frontend/src/api/agent.ts
import { apiClient, withWsToken, wsBase } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import type { AgentStatus } from "../types/agent.types";

/** Canonical WebSocket URL for the agent stream (carries the API token). */
export const AGENT_STREAM_URL = withWsToken(`${wsBase()}/api/agent/stream`);

export const agentApi = {
  getStatus: () =>
    withDemo(
      () => apiClient.get<AgentStatus>("/api/agent/status").then((r) => r.data),
      () => demo.agentStatus(),
      { isEmpty: (s) => !s.has_action },
    ),
  getHistory: (limit = 100) =>
    withDemo(
      () =>
        apiClient
          .get<Array<Record<string, unknown>>>("/api/agent/history", { params: { limit } })
          .then((r) => r.data),
      () => demo.agentHistory(limit),
      { isEmpty: (h) => h.length === 0 },
    ),
};
