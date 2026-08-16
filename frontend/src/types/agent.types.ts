// frontend/src/types/agent.types.ts
//
// AgentStatus is aliased from the backend-generated OpenAPI schema
// (./api.generated.ts). Regenerate with `make openapi`.

import type { components } from "./api.generated";

// The generated schema (AgentStatusResponse) exposes a flat `attention_weights`
// 3-vector (Price/News/Graph marginal importance). `attention_matrix` is a
// frontend-only enrichment: a real 3×3 row-stochastic cross-modal matrix when
// the source can provide one (the demo dataset, or a future backend field).
// It is optional, so live responses that omit it remain valid AgentStatus.
export type AgentStatus = components["schemas"]["AgentStatusResponse"] & {
  attention_matrix?: number[][] | null;
};

// AgentStreamMessage is a WebSocket envelope, NOT part of the REST OpenAPI
// surface (no route references it), so it cannot be generated and is kept in
// sync by hand with backend.api.schemas.AgentStreamMessage.
export type AgentStreamType = "action" | "veto" | "liquidate" | "heartbeat";

export interface AgentStreamMessage {
  type: AgentStreamType;
  ts: string;
  payload: Record<string, unknown>;
}
