// frontend/src/App.tsx
//
// Top-level application shell. Routes are driven by the URL hash so we
// don't need react-router for a 4-page app.

import { lazy, Suspense, useEffect, useState } from "react";
import { AppShell } from "./components/common/AppShell";
import { ErrorBoundary } from "./components/common/ErrorBoundary";

const Dashboard = lazy(() =>
  import("./pages/Dashboard").then((module) => ({ default: module.Dashboard })),
);
const Backtest = lazy(() =>
  import("./pages/Backtest").then((module) => ({ default: module.Backtest })),
);
const ArenaPage = lazy(() =>
  import("./pages/ArenaPage").then((module) => ({ default: module.ArenaPage })),
);
const Settings = lazy(() =>
  import("./pages/Settings").then((module) => ({ default: module.Settings })),
);

type View = "dashboard" | "backtest" | "arena" | "settings";

function hashToView(hash: string): View {
  const stripped = hash.replace(/^#\/?/, "");
  if (stripped === "backtest") return "backtest";
  if (stripped === "arena") return "arena";
  if (stripped === "settings") return "settings";
  return "dashboard";
}

export default function App() {
  const [view, setView] = useState<View>(hashToView(window.location.hash));

  useEffect(() => {
    const onHashChange = () => setView(hashToView(window.location.hash));
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  return (
    <ErrorBoundary>
      <AppShell active={view}>
        <Suspense fallback={<div className="lx-empty">Loading view…</div>}>
          {view === "dashboard" && <Dashboard />}
          {view === "backtest" && <Backtest />}
          {view === "arena" && <ArenaPage />}
          {view === "settings" && <Settings />}
        </Suspense>
      </AppShell>
    </ErrorBoundary>
  );
}
