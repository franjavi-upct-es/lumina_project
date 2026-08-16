// frontend/vitest.live.config.ts
//
// Opt-in live smoke test config. Runs ONLY *.live.test.ts against a real
// backend (default http://localhost:8000, override with LUMINA_API_BASE). The
// test self-skips when the backend is unreachable, so it is safe in CI.
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    globals: true,
    environment: "node",
    include: ["src/**/*.live.test.ts"],
    testTimeout: 15_000,
  },
});
