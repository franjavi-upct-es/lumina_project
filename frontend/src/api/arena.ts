// frontend/src/api/arena.ts
//
// REST client for the Spartan Arena endpoints. Mirrors the backtest.ts
// pattern: thin axios wrappers, no client-side caching. Each call routes
// through withDemo so the arena populates from the canonical demo run when the
// backend is offline/idle or when demo mode is forced. Calls addressed to the
// demo run id always resolve from the demo dataset.

import { apiClient } from "./client";
import { withDemo } from "./demo";
import * as demo from "./demo/dataset";
import { DEMO_ARENA_RUN_ID } from "./demo/dataset";
import type {
  ArenaRunCreatedResponse,
  ArenaRunMetadata,
  ArenaRunRequest,
  CounterfactualPair,
  DecisionRecord,
  DivergencePoint,
  RunSummary,
  StepExplanation,
} from "../types/arena.types";

interface ListOpts {
  limit?: number;
  offset?: number;
}

const isDemoRun = (runId: string) => runId === DEMO_ARENA_RUN_ID;

export async function startArenaRun(req: ArenaRunRequest): Promise<ArenaRunCreatedResponse> {
  return withDemo(
    () => apiClient.post<ArenaRunCreatedResponse>("/arena/run", req).then((r) => r.data),
    () => demo.startArena(),
  );
}

export async function getArenaRun(runId: string): Promise<ArenaRunMetadata> {
  return withDemo(
    () => apiClient.get<ArenaRunMetadata>(`/arena/runs/${runId}`).then((r) => r.data),
    () => demo.arenaRun(),
    { force: isDemoRun(runId) },
  );
}

export async function listArenaRuns(opts: ListOpts = {}): Promise<ArenaRunMetadata[]> {
  return withDemo(
    () => apiClient.get<ArenaRunMetadata[]>("/arena/runs", { params: opts }).then((r) => r.data),
    () => demo.arenaRuns(),
    { isEmpty: (r) => r.length === 0 },
  );
}

export async function getDecisions(
  runId: string,
  trajectoryId?: number,
  opts: ListOpts = {},
): Promise<DecisionRecord[]> {
  const params: Record<string, unknown> = { ...opts };
  if (trajectoryId !== undefined) params.trajectory_id = trajectoryId;
  return withDemo(
    () => apiClient.get<DecisionRecord[]>(`/arena/runs/${runId}/decisions`, { params }).then((r) => r.data),
    () => demo.arenaDecisions(runId, trajectoryId),
    { force: isDemoRun(runId), isEmpty: (r) => r.length === 0 },
  );
}

export async function getDivergences(runId: string, opts: ListOpts = {}): Promise<DivergencePoint[]> {
  return withDemo(
    () => apiClient.get<DivergencePoint[]>(`/arena/runs/${runId}/divergences`, { params: opts }).then((r) => r.data),
    () => demo.arenaDivergences(runId),
    { force: isDemoRun(runId), isEmpty: (r) => r.length === 0 },
  );
}

export async function getExplanations(runId: string, opts: ListOpts = {}): Promise<StepExplanation[]> {
  return withDemo(
    () => apiClient.get<StepExplanation[]>(`/arena/runs/${runId}/explanations`, { params: opts }).then((r) => r.data),
    () => demo.arenaExplanations(runId),
    { force: isDemoRun(runId), isEmpty: (r) => r.length === 0 },
  );
}

export async function getCounterfactualPairs(runId: string, opts: ListOpts = {}): Promise<CounterfactualPair[]> {
  return withDemo(
    () => apiClient.get<CounterfactualPair[]>(`/arena/runs/${runId}/pairs`, { params: opts }).then((r) => r.data),
    () => demo.arenaPairs(runId),
    { force: isDemoRun(runId), isEmpty: (r) => r.length === 0 },
  );
}

export async function getRunSummary(runId: string): Promise<RunSummary> {
  return withDemo(
    () => apiClient.get<RunSummary>(`/arena/runs/${runId}/summary`).then((r) => r.data),
    () => demo.arenaSummary(runId),
    { force: isDemoRun(runId) },
  );
}

export async function cancelArenaRun(runId: string): Promise<void> {
  await withDemo(
    () => apiClient.post(`/arena/runs/${runId}/cancel`).then(() => undefined),
    () => undefined,
    { force: isDemoRun(runId) },
  );
}
