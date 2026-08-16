// frontend/src/api/demo/index.ts
//
// The demo data layer. It lets the dashboard present a full, internally
// consistent example even when the backend is unreachable (offline), idle
// (reachable but no agent/arena/backtest data yet), or when the operator
// explicitly turns demo mode on.
//
// `withDemo(realCall, demoFactory, opts)` is the single entry point every API
// client routes through:
//   * Demo forced  → return demo data immediately.
//   * Real success → return it; if it's "empty" per opts.isEmpty, prefer demo
//                    (the user wants a well-presented example over a blank panel).
//   * Network error (backend unreachable) → fall back to demo data.
//   * Auth / contract / 5xx errors (backend answered) → rethrow so the single
//     BackendStatusBanner surfaces them instead of being masked by demo data.
//
// Whenever demo data is served, the shared connection store's `demoActive`
// flag is set (with a reason) so the DemoModeBanner can explain what the
// operator is looking at.

import axios from "axios";

import { useConnectionStore } from "../../store/connectionSlice";
import type { DemoReason } from "../../store/connectionSlice";

const DEMO_STORAGE_KEY = "lumina:demoMode";

/** Build-time switch: set VITE_DEMO_MODE=1 to force demo mode for a build. */
const ENV_DEMO = ((import.meta.env.VITE_DEMO_MODE ?? "") as string).toLowerCase();
const ENV_FORCES_DEMO = ENV_DEMO === "1" || ENV_DEMO === "true" || ENV_DEMO === "on";

/** Runtime override persisted in localStorage; "on" | "off" | null (auto). */
function storedPreference(): "on" | "off" | null {
  try {
    const v = window.localStorage.getItem(DEMO_STORAGE_KEY);
    return v === "on" || v === "off" ? v : null;
  } catch {
    return null;
  }
}

/** True when demo data should be served unconditionally (not just as fallback). */
export function isDemoForced(): boolean {
  const pref = storedPreference();
  if (pref === "on") return true;
  if (pref === "off") return false;
  return ENV_FORCES_DEMO;
}

/** Operator toggle. "auto" clears the override so demo only fills gaps. */
export function setDemoMode(mode: "on" | "off" | "auto"): void {
  try {
    if (mode === "auto") window.localStorage.removeItem(DEMO_STORAGE_KEY);
    else window.localStorage.setItem(DEMO_STORAGE_KEY, mode);
  } catch {
    /* storage unavailable (private mode) — ignore */
  }
  if (mode === "off") useConnectionStore.getState().setDemoActive(false);
  else if (mode === "on") useConnectionStore.getState().setDemoActive(true, "forced");
}

export function demoModePreference(): "on" | "off" | "auto" {
  return storedPreference() ?? "auto";
}

function markDemo(reason: DemoReason): void {
  useConnectionStore.getState().setDemoActive(true, reason);
}

function clearDemoIfAuto(): void {
  // Only clear when nothing is forcing demo; a forced session stays in demo.
  if (!isDemoForced()) useConnectionStore.getState().setDemoActive(false);
}

/** A network-level failure means the backend never answered (unreachable). */
function isNetworkError(err: unknown): boolean {
  if (axios.isCancel(err)) return false;
  if (axios.isAxiosError(err)) return !err.response;
  return false;
}

export interface WithDemoOpts<T> {
  /** Treat a successful-but-empty real response as a reason to show demo. */
  isEmpty?: (value: T) => boolean;
  /** Always serve demo for this call (e.g. the canonical demo arena run). */
  force?: boolean;
}

export async function withDemo<T>(
  realCall: () => Promise<T>,
  demoFactory: () => T,
  opts: WithDemoOpts<T> = {},
): Promise<T> {
  if (opts.force || isDemoForced()) {
    markDemo(opts.force && !isDemoForced() ? "empty" : "forced");
    return demoFactory();
  }
  try {
    const result = await realCall();
    if (opts.isEmpty?.(result)) {
      markDemo("empty");
      return demoFactory();
    }
    clearDemoIfAuto();
    return result;
  } catch (err) {
    if (axios.isCancel(err)) throw err; // let pollers treat aborts as aborts
    if (isNetworkError(err)) {
      markDemo("offline");
      return demoFactory();
    }
    throw err; // reachable backend returned an error — surface it
  }
}
