// frontend/src/store/connectionSlice.test.ts
import { describe, it, expect, beforeEach } from "vitest";
import { useConnectionStore, EXPECTED_API_VERSION } from "./connectionSlice";

beforeEach(() => {
  useConnectionStore.setState({
    apiReachable: null,
    streamConnected: false,
    authError: false,
    versionMismatch: false,
    serverVersion: null,
    demoActive: false,
    demoReason: null,
    latencyMs: null,
  });
});

describe("connectionSlice", () => {
  it("tracks reachability and auth", () => {
    const s = useConnectionStore.getState();
    s.setApiReachable(true);
    s.setAuthError(true);
    expect(useConnectionStore.getState().apiReachable).toBe(true);
    expect(useConnectionStore.getState().authError).toBe(true);
  });

  it("flags a MAJOR version mismatch only", () => {
    const s = useConnectionStore.getState();
    const major = EXPECTED_API_VERSION.split(".")[0];
    s.reportServerVersion(`${major}.9.9`);
    expect(useConnectionStore.getState().versionMismatch).toBe(false);
    s.reportServerVersion(`${Number(major) + 1}.0.0`);
    expect(useConnectionStore.getState().versionMismatch).toBe(true);
  });

  it("records demo activation with a reason and clears it", () => {
    const s = useConnectionStore.getState();
    s.setDemoActive(true, "offline");
    expect(useConnectionStore.getState().demoActive).toBe(true);
    expect(useConnectionStore.getState().demoReason).toBe("offline");
    s.setDemoActive(false);
    expect(useConnectionStore.getState().demoActive).toBe(false);
    expect(useConnectionStore.getState().demoReason).toBe(null);
  });

  it("stores latency", () => {
    useConnectionStore.getState().setLatencyMs(42);
    expect(useConnectionStore.getState().latencyMs).toBe(42);
  });
});
