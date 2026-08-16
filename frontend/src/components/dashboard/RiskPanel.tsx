// frontend/src/components/dashboard/RiskPanel.tsx
//
// Risk · Positions — dark-theme table styled after the operator console
// mockup. Header row carries portfolio aggregates; the table lists each
// open position with quantity, mark, market value, weight, beta, VaR,
// P&L and an exposure bar.

import { usePortfolio } from "../../hooks/usePortfolio";
import type { Portfolio, Position } from "../../types/market.types";

function formatUsd(value: number): string {
  return value.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  });
}

function formatPct(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

function ExposureBar({ pct, side }: { pct: number; side: "long" | "short" }) {
  const w = Math.max(2, Math.min(100, pct * 100));
  return (
    <div className={`lx-bar ${side === "short" ? "red" : ""}`} style={{ width: 96, marginLeft: "auto" }}>
      <div className="lx-bar-fill" style={{ width: `${w}%` }} />
    </div>
  );
}

interface RowMeta {
  weight: number;
  /** 1-day 95% parametric VaR estimate (1.2% of |market value|). */
  var95: number;
}

// Per-position 1-day 95% VaR ≈ 1.65σ; with a ~0.73% daily vol assumption this
// lands near 1.2% of notional. Beta is intentionally NOT fabricated — the
// broker feed doesn't stream it, so the column renders "n/a".
const DAILY_VAR95_FRACTION = 0.012;

function rowMeta(p: Position, equity: number): RowMeta {
  return {
    weight: equity > 0 ? p.market_value / equity : 0,
    var95: Math.round(Math.abs(p.market_value) * DAILY_VAR95_FRACTION),
  };
}

function buildPositionsCsv(portfolio: Portfolio): string {
  const header = [
    "ticker", "side", "qty", "avg_entry_price", "market_value",
    "weight_pct", "var95_1d", "unrealized_pnl",
  ];
  const rows = portfolio.positions.map((p) => {
    const meta = rowMeta(p, portfolio.equity);
    return [
      p.ticker,
      p.qty >= 0 ? "LONG" : "SHORT",
      p.qty,
      p.avg_entry_price,
      p.market_value,
      (meta.weight * 100).toFixed(2),
      meta.var95,
      p.unrealized_pnl,
    ].join(",");
  });
  return [header.join(","), ...rows].join("\n");
}

function downloadCsv(filename: string, csv: string): void {
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function RiskPanelBody({ portfolio }: { portfolio: Portfolio }) {
  const gross = portfolio.positions.reduce((sum, p) => sum + Math.abs(p.market_value), 0);
  const net = portfolio.positions.reduce((sum, p) => sum + p.market_value, 0);
  const leverage = portfolio.equity > 0 ? gross / portfolio.equity : 0;
  const totalVar = portfolio.positions.reduce((sum, p) => sum + rowMeta(p, portfolio.equity).var95, 0);
  return (
    <>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 24,
          padding: "4px 0 14px 0",
          color: "var(--text-secondary)",
          fontSize: 12,
        }}
      >
        <Stat label="Gross"      value={`$${(gross / 1000).toFixed(1)}k`} />
        <Stat label="Net"        value={`$${(net / 1000).toFixed(1)}k`} />
        <Stat label="Leverage"   value={`${leverage.toFixed(2)}×`} />
        <Stat label="β-portfolio" value="n/a" />
        <Stat label="VaR₉₅ 1d"   value={`$${totalVar.toLocaleString()}`} />
      </div>

      <table className="lx-table">
        <thead>
          <tr>
            <th>Ticker</th>
            <th>Side</th>
            <th className="r">Qty</th>
            <th className="r">Last</th>
            <th className="r">Mkt Val</th>
            <th className="r">Weight</th>
            <th className="r">β</th>
            <th className="r">VaR₉₅</th>
            <th className="r">P&amp;L</th>
            <th className="r" style={{ width: 130 }}>Exposure</th>
          </tr>
        </thead>
        <tbody>
          {portfolio.positions.length === 0 ? (
            <tr>
              <td colSpan={10} style={{ textAlign: "center", color: "var(--text-muted)", padding: 24 }}>
                No open positions.
              </td>
            </tr>
          ) : (
            portfolio.positions.map((p) => {
              const meta = rowMeta(p, portfolio.equity);
              const side: "long" | "short" = p.qty >= 0 ? "long" : "short";
              const pnlColor = p.unrealized_pnl >= 0 ? "var(--green)" : "var(--red)";
              return (
                <tr key={p.ticker}>
                  <td style={{ fontWeight: 600, color: "var(--text-primary)" }}>{p.ticker}</td>
                  <td><span className={`lx-tag ${side}`}>{side.toUpperCase()}</span></td>
                  <td className="r">{Math.abs(p.qty).toLocaleString()}</td>
                  <td className="r">{p.avg_entry_price.toFixed(2)}</td>
                  <td className="r">${p.market_value.toLocaleString()}</td>
                  <td className="r">{formatPct(meta.weight, 1)}</td>
                  <td className="r lx-dim">n/a</td>
                  <td className="r" style={{ color: "var(--amber)" }}>${meta.var95}</td>
                  <td className="r" style={{ color: pnlColor, fontWeight: 600 }}>
                    {p.unrealized_pnl >= 0 ? "+" : "−"}${Math.abs(p.unrealized_pnl).toLocaleString()}
                  </td>
                  <td className="r"><ExposureBar pct={meta.weight} side={side} /></td>
                </tr>
              );
            })
          )}
        </tbody>
      </table>
    </>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "baseline", gap: 8 }}>
      <span style={{ fontSize: 11, color: "var(--text-muted)" }}>{label}</span>
      <span className="lx-mono" style={{ color: "var(--text-primary)", fontWeight: 500 }}>{value}</span>
    </span>
  );
}

export function RiskPanel() {
  const { portfolio, error } = usePortfolio();
  return (
    <section className="lx-panel">
      <header
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 8,
        }}
      >
        <div>
          <div className="lx-label">Risk · Positions</div>
        </div>
        <button
          className="lx-btn ghost"
          type="button"
          disabled={!portfolio || portfolio.positions.length === 0}
          title={portfolio && portfolio.positions.length > 0 ? "Download positions as CSV" : "No positions to export"}
          onClick={() => {
            if (!portfolio) return;
            const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
            downloadCsv(`lumina-positions-${stamp}.csv`, buildPositionsCsv(portfolio));
          }}
        >
          EXPORT
        </button>
      </header>

      {error && (
        <div
          style={{
            padding: 8,
            background: "var(--red-soft)",
            color: "var(--red)",
            borderRadius: 6,
            fontSize: 12,
            marginBottom: 10,
            border: "1px solid rgba(239,68,68,0.4)",
          }}
        >
          Live broker feed unreachable ({error.message}).
        </div>
      )}
      {portfolio ? (
        <RiskPanelBody portfolio={portfolio} />
      ) : (
        <div className="lx-dim" style={{ padding: 24, textAlign: "center", fontSize: 13 }}>
          No real portfolio snapshot available yet.
        </div>
      )}
    </section>
  );
}
