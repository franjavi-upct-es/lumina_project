// frontend/src/api/demo/withDemo.test.ts
import { describe, it, expect, beforeEach, vi } from "vitest";
import { AxiosError } from "axios";

import { withDemo, setDemoMode, isDemoForced, demoModePreference } from "./index";
import { useConnectionStore } from "../../store/connectionSlice";

function netError(): AxiosError {
  return new AxiosError("Network Error", "ERR_NETWORK");
}
function httpError(status: number): AxiosError {
  const err = new AxiosError("HTTP", "ERR_BAD_REQUEST");
  // minimal AxiosResponse shape — only `status`/presence matters to withDemo
  err.response = { status } as never;
  return err;
}

beforeEach(() => {
  window.localStorage.clear();
  useConnectionStore.setState({ demoActive: false, demoReason: null });
});

describe("withDemo", () => {
  it("returns the real result when the call succeeds and is non-empty", async () => {
    const out = await withDemo(() => Promise.resolve("real"), () => "demo");
    expect(out).toBe("real");
    expect(useConnectionStore.getState().demoActive).toBe(false);
  });

  it("falls back to demo when the backend is unreachable", async () => {
    const out = await withDemo(() => Promise.reject(netError()), () => "demo");
    expect(out).toBe("demo");
    expect(useConnectionStore.getState().demoActive).toBe(true);
    expect(useConnectionStore.getState().demoReason).toBe("offline");
  });

  it("falls back to demo when a real response is empty", async () => {
    const out = await withDemo(
      () => Promise.resolve([] as number[]),
      () => [1, 2, 3],
      { isEmpty: (v) => v.length === 0 },
    );
    expect(out).toEqual([1, 2, 3]);
    expect(useConnectionStore.getState().demoReason).toBe("empty");
  });

  it("rethrows when the backend answers with an auth/HTTP error (no masking)", async () => {
    await expect(withDemo(() => Promise.reject(httpError(401)), () => "demo")).rejects.toBeInstanceOf(
      AxiosError,
    );
    expect(useConnectionStore.getState().demoActive).toBe(false);
  });

  it("serves demo unconditionally when forced", async () => {
    setDemoMode("on");
    expect(isDemoForced()).toBe(true);
    const realCall = vi.fn(() => Promise.resolve("real"));
    const out = await withDemo(realCall, () => "demo");
    expect(out).toBe("demo");
    expect(realCall).not.toHaveBeenCalled();
  });

  it("force option serves demo for a specific call only", async () => {
    const out = await withDemo(() => Promise.resolve("real"), () => "demo", { force: true });
    expect(out).toBe("demo");
  });

  it("setDemoMode round-trips the preference", () => {
    expect(demoModePreference()).toBe("auto");
    setDemoMode("on");
    expect(demoModePreference()).toBe("on");
    setDemoMode("off");
    expect(demoModePreference()).toBe("off");
    setDemoMode("auto");
    expect(demoModePreference()).toBe("auto");
  });
});
