// frontend/src/api/client.ts
import axios, { type AxiosError } from "axios";

import { useConnectionStore } from "../store/connectionSlice";

/** Per-request options callers may forward (e.g. an AbortSignal from usePolling). */
export interface RequestOpts {
  signal?: AbortSignal;
}

// Same-origin by default. In dev, Vite proxies `/api` and the WebSocket routes
// to the backend (see vite.config.ts), so the app needs no CORS and no
// absolute URL. Set VITE_API_BASE / VITE_WS_BASE to target a remote backend.
const API_BASE = import.meta.env.VITE_API_BASE ?? "";

// The API key may be overridden at runtime from the Settings page (persisted
// in localStorage under "lumina:settings"). We read it on every request rather
// than freezing it at module load, so editing the key in Settings takes effect
// immediately — no page reload required. Falls back to the build-time
// VITE_API_KEY when no runtime override is set.
const ENV_API_KEY = import.meta.env.VITE_API_KEY || "";
const SETTINGS_STORAGE_KEY = "lumina:settings";

export function getApiKey(): string {
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as { apiKey?: unknown };
      if (typeof parsed.apiKey === "string" && parsed.apiKey.trim() !== "") {
        return parsed.apiKey.trim();
      }
    }
  } catch {
    /* malformed/unavailable storage — fall through to the env key */
  }
  return ENV_API_KEY;
}

const WEAK_DEFAULT_API_KEY = "change_me_in_production";
if (import.meta.env.DEV && (ENV_API_KEY === "" || ENV_API_KEY === WEAK_DEFAULT_API_KEY)) {
  console.warn(
    `[Lumina] VITE_API_KEY is ${ENV_API_KEY === "" ? "empty" : "the placeholder value"}. ` +
      "Requests only succeed while the backend runs with ENVIRONMENT=development and " +
      "no API_KEY set, or set the API key in Settings / VITE_API_KEY to match the backend.",
  );
}

/**
 * Resolve the WebSocket origin. When VITE_WS_BASE is unset we derive it from
 * the page origin so the Vite dev proxy can forward it same-origin (and prod
 * behind a reverse proxy works without configuration).
 */
export function wsBase(): string {
  const explicit = import.meta.env.VITE_WS_BASE;
  if (explicit) return explicit;
  if (typeof window !== "undefined" && window.location?.host) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}`;
  }
  return "ws://localhost:8000";
}

/** Append the API key as a `token` query param for WebSocket URLs. */
export function withWsToken(url: string): string {
  const key = getApiKey();
  if (!key) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(key)}`;
}

export const apiClient = axios.create({
  baseURL: API_BASE,
  headers: { "Content-Type": "application/json" },
  timeout: 10_000,
});

// Stamp the current API key on every outgoing request so a key changed in
// Settings is picked up without a reload.
apiClient.interceptors.request.use((config) => {
  config.headers.set("x-api-key", getApiKey());
  return config;
});

// Feed connectivity, auth, and contract-version signals into the shared store
// so the UI can show one authoritative banner instead of silent per-panel
// failures (audit #5, #11, #12).
function noteVersion(headers: unknown): void {
  const v = (headers as Record<string, unknown> | undefined)?.["x-api-version"];
  if (typeof v === "string") useConnectionStore.getState().reportServerVersion(v);
}

// The backend's ObservabilityMiddleware sets x-response-time-ms (exposed via
// CORS). Surface it as the dashboard's real latency KPI.
function noteLatency(headers: unknown): void {
  const v = (headers as Record<string, unknown> | undefined)?.["x-response-time-ms"];
  const ms = typeof v === "string" ? Number(v) : typeof v === "number" ? v : NaN;
  if (Number.isFinite(ms)) useConnectionStore.getState().setLatencyMs(ms);
}

apiClient.interceptors.response.use(
  (response) => {
    const conn = useConnectionStore.getState();
    conn.setApiReachable(true);
    conn.setAuthError(false);
    noteVersion(response.headers);
    noteLatency(response.headers);
    return response;
  },
  (err: AxiosError) => {
    const conn = useConnectionStore.getState();
    if (err.response) {
      // The backend answered: it's reachable. Inspect for auth + version.
      conn.setApiReachable(true);
      noteVersion(err.response.headers);
      if (err.response.status === 401 || err.response.status === 403) {
        conn.setAuthError(true);
      }
    } else if (err.code !== "ERR_CANCELED" && !axios.isCancel(err)) {
      // No response and not a cancelled request => backend unreachable.
      conn.setApiReachable(false);
    }
    return Promise.reject(err);
  },
);
