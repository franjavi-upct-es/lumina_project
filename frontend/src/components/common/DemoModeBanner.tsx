// frontend/src/components/common/DemoModeBanner.tsx
//
// A calm, informational strip shown whenever the dashboard is presenting demo
// (synthetic) data — because the backend is unreachable, idle/empty, or demo
// mode was turned on in Settings. It is deliberately distinct from the red/amber
// BackendStatusBanner (which signals problems): demo data is a feature, not a
// fault, so this banner is neutral and offers a one-click switch to live data.

import { useConnectionStore } from "../../store/connectionSlice";
import { setDemoMode } from "../../api/demo";

const REASON_TEXT: Record<string, string> = {
  forced: "Demo mode is on — showing a synthetic example account (1972 → today).",
  offline: "Backend unreachable — showing a synthetic example account so the dashboard stays useful.",
  empty: "Backend is reachable but some panels have no data yet — filling them with synthetic example data.",
};

export function DemoModeBanner() {
  const demoActive = useConnectionStore((s) => s.demoActive);
  const demoReason = useConnectionStore((s) => s.demoReason);
  const authError = useConnectionStore((s) => s.authError);

  // The auth/version/unreachable banner takes precedence for hard failures.
  if (!demoActive || authError) return null;

  const text = REASON_TEXT[demoReason ?? "forced"] ?? REASON_TEXT.forced;

  return (
    <div
      role="status"
      style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        padding: "7px 20px",
        background: "rgba(74, 144, 217, 0.12)",
        color: "var(--accent-bright, #5ba6f5)",
        borderBottom: "1px solid rgba(74, 144, 217, 0.4)",
        fontFamily: "var(--font-mono)",
        fontSize: 12,
        position: "sticky",
        top: 0,
        zIndex: 6,
      }}
    >
      <span
        className="lx-dot"
        style={{ background: "currentColor", boxShadow: "0 0 8px currentColor" }}
      />
      <strong style={{ letterSpacing: "0.08em" }}>DEMO DATA</strong>
      <span style={{ flex: 1, opacity: 0.9 }}>{text}</span>
      {demoReason === "forced" ? (
        <button type="button" onClick={() => setDemoMode("auto")} style={btnStyle}>
          Use live data
        </button>
      ) : (
        <button type="button" onClick={() => window.location.reload()} style={btnStyle}>
          Retry backend
        </button>
      )}
    </div>
  );
}

const btnStyle: React.CSSProperties = {
  background: "transparent",
  border: "1px solid currentColor",
  color: "currentColor",
  borderRadius: 4,
  padding: "2px 10px",
  cursor: "pointer",
  font: "inherit",
};
