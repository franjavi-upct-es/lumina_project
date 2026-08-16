// frontend/src/test/connectivity.live.test.ts
//
// OPT-IN live smoke test. Run with: `npm run test:live`.
// Hits a real backend (default http://localhost:8000; override LUMINA_API_BASE)
// to confirm end-to-end connectivity. Self-skips when the backend is
// unreachable, so it never breaks CI where no server is running.
import { describe, it, expect, beforeAll } from "vitest";

// Read env without depending on @types/node (this file runs under vitest's
// node environment, where globalThis.process is available at runtime).
const ENV = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env ?? {};
const BASE = ENV.LUMINA_API_BASE ?? "http://localhost:8000";
const API_KEY = ENV.LUMINA_API_KEY ?? "";

let reachable = false;

async function call(path: string): Promise<Response | null> {
  try {
    return await fetch(`${BASE}${path}`, {
      headers: API_KEY ? { "x-api-key": API_KEY } : undefined,
    });
  } catch {
    return null;
  }
}

beforeAll(async () => {
  const res = await call("/api/monitoring/health");
  reachable = res !== null;
});

describe("live backend connectivity", () => {
  it("monitoring/health responds with a known status", async (ctx) => {
    if (!reachable) ctx.skip();
    const res = await call("/api/monitoring/health");
    expect(res).not.toBeNull();
    expect(res!.ok).toBe(true);
    const body = (await res!.json()) as { status: string };
    expect(["ok", "degraded", "down"]).toContain(body.status);
  });

  it("advertises an x-api-version header", async (ctx) => {
    if (!reachable) ctx.skip();
    const res = await call("/api/monitoring/health");
    expect(res!.headers.get("x-api-version")).toBeTruthy();
  });

  it("serves the portfolio endpoint (auth permitting)", async (ctx) => {
    if (!reachable) ctx.skip();
    const res = await call("/api/portfolio");
    expect(res).not.toBeNull();
    // 200 with a key, or 401/403 without — both prove the route is wired.
    expect([200, 401, 403]).toContain(res!.status);
  });
});
