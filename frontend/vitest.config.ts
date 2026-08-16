// frontend/vitest.config.ts
//
// Default test run: fast, offline, deterministic. The opt-in live smoke test
// (*.live.test.ts) is excluded here and runs via `npm run test:live`
// (vitest.live.config.ts) against a real backend.
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    globals: true,
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    exclude: ["**/node_modules/**", "src/**/*.live.test.ts"],
    coverage: {
      provider: "v8",
      include: ["src/**/*.{ts,tsx}"],
      exclude: ["src/types/**", "src/**/*.test.{ts,tsx}", "src/test/**"],
    },
  },
});
