// frontend/src/api/demo/dataset.ts
//
// Deterministic "house account" narrative used to present a fully-populated
// dashboard when the backend has no data yet (fresh install, no workers, no
// trained model) or is unreachable. The story: an account opened on
// 1972-01-03 with $10,000, compounding through every major market regime
// (1973–74 bear, 1987 Black Monday, 2000 dot-com, 2008 GFC, 2020 COVID, 2022)
// to a multi-million-dollar book today, with a trained agent, historical
// backtests and a finished Spartan-Arena run.
//
// Everything is derived from ONE seeded series so the equity curve, KPIs,
// positions, agent decision and arena are internally consistent. The same
// spec is mirrored by the backend seed (scripts/seed_demo.py) so the live API
// can serve the identical narrative.
//
// IMPORTANT: this module returns objects that match the backend wire types in
// src/types/* verbatim (snake_case), so callers cannot tell demo data from a
// real API response apart from the `demoActive` connection flag.

import type {
  AgentStatus,
} from "../../types/agent.types";
import type { BacktestResult } from "../../types/backtest.types";
import type { HealthResponse } from "../../types/monitoring.types";
import type {
  EquityPoint,
  OHLCV,
  Portfolio,
  PortfolioHistoryResponse,
  Position,
} from "../../types/market.types";
import type { KillSwitchResponse, KillSwitchState } from "../../types/risk.types";
import type {
  ArenaRunCreatedResponse,
  ArenaRunMetadata,
  CounterfactualPair,
  DecisionRecord,
  DivergencePoint,
  RunSummary,
  StepExplanation,
} from "../../types/arena.types";

// ── Narrative constants ────────────────────────────────────────────────────

const INCEPTION = Date.UTC(1972, 0, 3); // 1972-01-03
const INITIAL_CAPITAL = 10_000;
/** Long-run drift / vol per month for the master equity path. */
const MONTHLY_DRIFT = 1.0132; // compounds $10k (1972) into a multi-million book
const MONTHLY_VOL = 0.052;
/** Stable run id so the demo arena run is addressable across calls. */
export const DEMO_ARENA_RUN_ID = "00000000-0000-4000-8000-0000000a4e7a";
export const DEMO_TICKER = "AAPL";

// Crisis windows layered onto the drift, [startEpoch, endEpoch, monthlyShock].
const CRISES: Array<[number, number, number]> = [
  [Date.UTC(1973, 0), Date.UTC(1974, 9), -0.06], // 1973–74 bear market
  [Date.UTC(1987, 9), Date.UTC(1987, 11), -0.18], // Black Monday
  [Date.UTC(2000, 2), Date.UTC(2002, 9), -0.035], // dot-com unwind
  [Date.UTC(2008, 8), Date.UTC(2009, 2), -0.085], // GFC
  [Date.UTC(2020, 1), Date.UTC(2020, 3), -0.15], // COVID crash
  [Date.UTC(2022, 0), Date.UTC(2022, 9), -0.03], // 2022 drawdown
];

const BOOK: Array<{ ticker: string; ref: number; weight: number }> = [
  { ticker: "SPY", ref: 548, weight: 0.30 },
  { ticker: "AAPL", ref: 229, weight: 0.16 },
  { ticker: "MSFT", ref: 430, weight: 0.14 },
  { ticker: "NVDA", ref: 126, weight: 0.13 },
  { ticker: "GOOGL", ref: 178, weight: 0.10 },
  { ticker: "AMZN", ref: 188, weight: 0.09 },
  { ticker: "QQQ", ref: 480, weight: 0.08 },
];

// ── Seeded PRNG (mulberry32) ────────────────────────────────────────────────

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box–Muller standard normal from a uniform generator. */
function gaussian(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function shockAt(epoch: number): number {
  let shock = 0;
  for (const [start, end, monthly] of CRISES) {
    if (epoch >= start && epoch <= end) shock += monthly;
  }
  return shock;
}

// ── Master equity path (monthly, 1972 → now) ───────────────────────────────

interface MasterSeries {
  monthly: EquityPoint[];
  equity: number;
  peak: number;
}

let _master: MasterSeries | null = null;

function buildMaster(): MasterSeries {
  if (_master) return _master;
  const rng = mulberry32(0x1972);
  const now = Date.now();
  const monthly: EquityPoint[] = [];
  let value = INITIAL_CAPITAL;
  let peak = INITIAL_CAPITAL;
  const start = new Date(INCEPTION);
  for (let d = new Date(start); d.getTime() <= now; d.setUTCMonth(d.getUTCMonth() + 1)) {
    const epoch = d.getTime();
    const step = MONTHLY_DRIFT + shockAt(epoch) + gaussian(rng) * MONTHLY_VOL;
    value = Math.max(INITIAL_CAPITAL * 0.4, value * step);
    peak = Math.max(peak, value);
    monthly.push({ time: new Date(epoch).toISOString(), equity: round2(value) });
  }
  // Land just below the all-time peak so a small live drawdown is visible.
  const equity = round2(peak * 0.978);
  monthly[monthly.length - 1] = { ...monthly[monthly.length - 1], equity };
  _master = { monthly, equity, peak: round2(peak) };
  return _master;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

// Build a geometric path of `n` points from `startVal` to exactly `endVal`
// with seeded noise. Used to densify short ranges to a believable wiggle that
// still terminates at the canonical current equity.
function densePath(n: number, startVal: number, endVal: number, vol: number, seed: number): number[] {
  if (n <= 1) return [endVal];
  const rng = mulberry32(seed);
  const rawSteps: number[] = [];
  for (let i = 0; i < n - 1; i += 1) rawSteps.push(Math.exp(gaussian(rng) * vol));
  const rawGrowth = rawSteps.reduce((a, b) => a * b, 1);
  const adjust = Math.pow(endVal / startVal / rawGrowth, 1 / (n - 1));
  const out: number[] = [startVal];
  let v = startVal;
  for (const s of rawSteps) {
    v *= s * adjust;
    out.push(v);
  }
  out[out.length - 1] = endVal; // guarantee exact landing
  return out.map(round2);
}

// ── Public generators ───────────────────────────────────────────────────────

export function portfolioHistory(range: string): PortfolioHistoryResponse {
  const master = buildMaster();
  const now = Date.now();
  const r = range.toUpperCase();

  if (r === "ALL") return { history: master.monthly };

  let spanMs: number;
  let points: number;
  let vol: number;
  switch (r) {
    case "1D":
      spanMs = 24 * 3600 * 1000;
      points = 48;
      vol = 0.0008;
      break;
    case "7D":
      spanMs = 7 * 24 * 3600 * 1000;
      points = 56;
      vol = 0.004;
      break;
    case "30D":
      spanMs = 30 * 24 * 3600 * 1000;
      points = 30;
      vol = 0.008;
      break;
    case "YTD": {
      const yearStart = Date.UTC(new Date(now).getUTCFullYear(), 0, 1);
      spanMs = now - yearStart;
      points = Math.max(30, Math.round(spanMs / (24 * 3600 * 1000) / 5));
      vol = 0.012;
      break;
    }
    case "90D":
    default:
      spanMs = 90 * 24 * 3600 * 1000;
      points = 90;
      vol = 0.01;
      break;
  }

  const startVal = round2(master.equity / growthFactor(r));
  const path = densePath(points, startVal, master.equity, vol, hashSeed(r));
  const history: EquityPoint[] = path.map((equity, i) => ({
    time: new Date(now - spanMs + (spanMs * i) / (points - 1)).toISOString(),
    equity,
  }));
  return { history };
}

// Approximate prior-period growth so each range starts at a sensible value.
function growthFactor(range: string): number {
  switch (range) {
    case "1D":
      return 1.004;
    case "7D":
      return 1.012;
    case "30D":
      return 1.028;
    case "YTD":
      return 1.14;
    case "90D":
    default:
      return 1.06;
  }
}

function hashSeed(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i += 1) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function portfolio(): Portfolio {
  const master = buildMaster();
  const equity = master.equity;
  const cashFrac = 0.06;
  const cash = round2(equity * cashFrac);
  const invested = equity - cash;
  const positions: Position[] = BOOK.map((b, i) => {
    const rng = mulberry32(hashSeed(b.ticker));
    const marketValue = round2(invested * b.weight);
    const last = round2(b.ref * (0.96 + rng() * 0.08));
    const qty = Math.round(marketValue / last);
    const pnlFrac = (rng() - 0.35) * 0.4; // skew positive — long-term winners
    const costBasis = round2(marketValue / (1 + pnlFrac));
    const avgEntry = round2(costBasis / Math.max(1, qty));
    return {
      ticker: b.ticker,
      qty: i === BOOK.length - 1 && rng() > 0.7 ? -qty : qty, // an occasional short
      avg_entry_price: avgEntry,
      market_value: marketValue,
      unrealized_pnl: round2(marketValue - qty * avgEntry),
    };
  });
  return {
    equity,
    cash,
    buying_power: round2(cash * 2),
    peak_equity: master.peak,
    drawdown_pct: round2(Math.max(0, (master.peak - equity) / master.peak)),
    positions,
  };
}

/**
 * A 3×3 row-stochastic cross-modal attention matrix (Price / News / Graph).
 * Diagonal-dominant, rows sum to 1 (softmax output), deterministic.
 */
export function attentionMatrix(): number[][] {
  const base = [
    [0.62, 0.23, 0.15],
    [0.28, 0.54, 0.18],
    [0.19, 0.21, 0.60],
  ];
  return base.map((row) => {
    const sum = row.reduce((a, b) => a + b, 0);
    return row.map((v) => round3(v / sum));
  });
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

export function agentStatus(): AgentStatus {
  const matrix = attentionMatrix();
  // Marginal modality importance = column means of the attention matrix.
  const marg = [0, 1, 2].map((j) => round3((matrix[0][j] + matrix[1][j] + matrix[2][j]) / 3));
  const sum = marg.reduce((a, b) => a + b, 0);
  const weights = marg.map((v) => round3(v / sum));
  return {
    current_action: 0.42,
    uncertainty: 0.27,
    gate_active: false,
    consecutive_vetoes: 0,
    has_action: true,
    last_update: new Date().toISOString(),
    attention_weights: weights,
    // Frontend-only enrichment consumed by AttentionHeatmap (see agent.types.ts).
    attention_matrix: matrix,
  };
}

export function agentHistory(limit = 100): Array<Record<string, unknown>> {
  const rng = mulberry32(0xA9E7);
  const now = Date.now();
  const n = Math.min(limit, 60);
  const out: Array<Record<string, unknown>> = [];
  for (let i = 0; i < n; i += 1) {
    const action = round3((rng() - 0.45) * 1.4);
    out.push({
      ts: new Date(now - i * 5 * 60 * 1000).toISOString(),
      action: Math.max(-1, Math.min(1, action)),
      uncertainty: round3(0.15 + rng() * 0.4),
      gate_active: rng() > 0.88,
      ticker: "SPY",
    });
  }
  return out;
}

export function health(killSwitch: KillSwitchState = "NORMAL"): HealthResponse {
  return {
    status: killSwitch === "LIQUIDATE_ALL" ? "down" : killSwitch === "CLOSE_ONLY" ? "degraded" : "ok",
    components: {
      redis: { connected: true, latency_ms: 0.8 },
      timescale: { connected: true, latency_ms: 1.6 },
      broker: { connected: true, equity: buildMaster().equity },
      kill_switch: { state: killSwitch },
    },
  };
}

export function ohlcv(ticker: string, start: string, end: string): OHLCV[] {
  const ref = BOOK.find((b) => b.ticker === ticker.toUpperCase())?.ref ?? 200;
  const startMs = Date.parse(start) || Date.now() - 90 * 24 * 3600 * 1000;
  const endMs = Date.parse(end) || Date.now();
  const dayMs = 24 * 3600 * 1000;
  const days = Math.max(1, Math.min(750, Math.round((endMs - startMs) / dayMs)));
  const rng = mulberry32(hashSeed(`${ticker}:${start}`));
  const out: OHLCV[] = [];
  let close = ref * (0.7 + rng() * 0.2);
  for (let i = 0; i < days; i += 1) {
    const open = close;
    const drift = 1 + (rng() - 0.48) * 0.03;
    close = round2(open * drift);
    const high = round2(Math.max(open, close) * (1 + rng() * 0.012));
    const low = round2(Math.min(open, close) * (1 - rng() * 0.012));
    out.push({
      time: new Date(startMs + i * dayMs).toISOString(),
      open: round2(open),
      high,
      low,
      close,
      volume: Math.round(2_000_000 + rng() * 8_000_000),
    });
  }
  return out;
}

// ── Backtests ───────────────────────────────────────────────────────────────

function backtestEquityCurve(seed: number, totalReturn: number, points = 120): EquityPoint[] {
  const start = 100_000;
  const end = start * (1 + totalReturn);
  const path = densePath(points, start, end, 0.018, seed);
  const now = Date.now();
  const span = points * 24 * 3600 * 1000;
  return path.map((equity, i) => ({
    time: new Date(now - span + i * 24 * 3600 * 1000).toISOString(),
    equity,
  }));
}

const DEMO_BACKTESTS: BacktestResult[] = [
  mkBacktest("bt_spy_momentum", 0.184, 1.62, 0.097),
  mkBacktest("bt_tech_basket", 0.276, 1.41, 0.153),
  mkBacktest("bt_meanrev_qqq", 0.092, 0.88, 0.061),
  mkBacktest("bt_allweather", 0.061, 1.12, 0.034),
];

function mkBacktest(runId: string, ret: number, sharpe: number, dd: number): BacktestResult {
  return {
    run_id: runId,
    status: "completed",
    total_return: ret,
    sharpe,
    max_drawdown: dd,
    failure_reason: null,
    equity_curve: backtestEquityCurve(hashSeed(runId), ret),
  };
}

export function backtestRuns(): BacktestResult[] {
  return DEMO_BACKTESTS.map((b) => ({ ...b }));
}

export function backtestResult(runId: string): BacktestResult {
  const found = DEMO_BACKTESTS.find((b) => b.run_id === runId);
  if (found) return { ...found };
  // A freshly-submitted demo run: synthesize a completed result so the page
  // doesn't poll forever offline.
  const ret = 0.05 + (hashSeed(runId) % 200) / 1000;
  return mkBacktest(runId, round3(ret), 1.2, 0.08);
}

export function runBacktest(runId: string): BacktestResult {
  // Return immediately as completed in demo mode (no worker to wait on).
  return backtestResult(runId);
}

// ── Arena ───────────────────────────────────────────────────────────────────

const ARENA_TRAJECTORIES = 6;
const ARENA_STEPS = 60;
const ARENA_START = Date.UTC(2024, 4, 1);
const ARENA_STEP_MS = 6 * 3600 * 1000;
const ACTION_KINDS = ["BUY", "SELL", "HOLD", "REDUCE", "INCREASE"] as const;

export function arenaRun(): ArenaRunMetadata {
  return {
    run_id: DEMO_ARENA_RUN_ID,
    status: "COMPLETED",
    ticker: DEMO_TICKER,
    start_date: new Date(ARENA_START).toISOString(),
    end_date: new Date(ARENA_START + ARENA_STEPS * ARENA_STEP_MS).toISOString(),
    n_trajectories: ARENA_TRAJECTORIES,
    mc_seeds: Array.from({ length: ARENA_TRAJECTORIES }, (_, i) => 7000 + i),
    playback_multiplier: 100,
    created_at: new Date(ARENA_START - 3600 * 1000).toISOString(),
    completed_at: new Date(ARENA_START + ARENA_STEPS * ARENA_STEP_MS + 1800 * 1000).toISOString(),
    failure_reason: null,
  };
}

export function arenaRuns(): ArenaRunMetadata[] {
  return [arenaRun()];
}

export function arenaDecisions(_runId: string, trajectoryId?: number): DecisionRecord[] {
  const out: DecisionRecord[] = [];
  for (let t = 0; t < ARENA_TRAJECTORIES; t += 1) {
    if (trajectoryId !== undefined && t !== trajectoryId) continue;
    const rng = mulberry32(7000 + t);
    let price = 190;
    for (let s = 0; s < ARENA_STEPS; s += 1) {
      const open = price;
      price = round2(price * (1 + (rng() - 0.48 + t * 0.004) * 0.04));
      const ts = new Date(ARENA_START + s * ARENA_STEP_MS).toISOString();
      const action = round3((rng() - 0.5) * 1.6);
      const matrix = attentionMatrix();
      out.push({
        record_id: `${DEMO_ARENA_RUN_ID}-t${t}-s${s}`,
        run_id: DEMO_ARENA_RUN_ID,
        trajectory_id: t,
        step_index: s,
        sim_timestamp: ts,
        wall_timestamp: ts,
        ticker: DEMO_TICKER,
        ohlcv: {
          open: round2(open),
          high: round2(Math.max(open, price) * 1.01),
          low: round2(Math.min(open, price) * 0.99),
          close: price,
          volume: Math.round(3_000_000 + rng() * 5_000_000),
        },
        action_kind: ACTION_KINDS[Math.floor(rng() * ACTION_KINDS.length)],
        action_vector: [action, round3(rng()), round3(rng()), round3(rng())],
        confidence: round3(0.5 + rng() * 0.45),
        uncertainty: round3(0.1 + rng() * 0.5),
        realized_reward: round3((rng() - 0.42 + t * 0.01) * 2),
        state_artifact_path: `artifacts/arena/${DEMO_ARENA_RUN_ID}/t${t}/s${s}.npz`,
        attribution: {
          cross_modal: { price: matrix[0][0], news: matrix[0][1], graph: matrix[0][2] },
          tft_vsn_top: [
            { feature: "rsi_14", weight: round3(rng()), state: "overbought" },
            { feature: "macd", weight: round3(rng()), state: "neutral" },
          ],
          gat_edges_top: [
            { source_ticker: DEMO_TICKER, target_ticker: "MSFT", coefficient: round3(rng()) },
            { source_ticker: DEMO_TICKER, target_ticker: "NVDA", coefficient: round3(rng()) },
          ],
          llm_top_tokens: [
            ["earnings", round3(rng())],
            ["guidance", round3(rng())],
          ],
        },
        mc_seed: 7000 + t,
      });
    }
  }
  return out;
}

export function arenaDivergences(_runId: string): DivergencePoint[] {
  const rng = mulberry32(0xD1E7);
  const steps = [8, 17, 26, 38, 49];
  return steps.map((step) => {
    const best = Math.floor(rng() * ARENA_TRAJECTORIES);
    let worst = Math.floor(rng() * ARENA_TRAJECTORIES);
    if (worst === best) worst = (worst + 1) % ARENA_TRAJECTORIES;
    const bestSharpe = round3(0.8 + rng() * 1.4);
    const worstSharpe = round3(-0.6 + rng() * 0.8);
    return {
      run_id: DEMO_ARENA_RUN_ID,
      step_index: step,
      sim_timestamp: new Date(ARENA_START + step * ARENA_STEP_MS).toISOString(),
      best_trajectory_id: best,
      worst_trajectory_id: worst,
      best_action_vector: [round3(rng()), round3(rng()), round3(rng()), round3(rng())],
      worst_action_vector: [round3(-rng()), round3(rng()), round3(rng()), round3(rng())],
      action_l2_distance: round3(0.5 + rng()),
      best_subsequent_sharpe: bestSharpe,
      worst_subsequent_sharpe: worstSharpe,
      sharpe_delta: round3(bestSharpe - worstSharpe),
    };
  });
}

export function arenaPairs(_runId: string): CounterfactualPair[] {
  return arenaDivergences(_runId).map((d, i) => ({
    pair_id: `${DEMO_ARENA_RUN_ID}-pair-${i}`,
    run_id: DEMO_ARENA_RUN_ID,
    divergence_step_index: d.step_index,
    sim_timestamp: d.sim_timestamp,
    state_artifact_path: `artifacts/arena/${DEMO_ARENA_RUN_ID}/pairs/${i}.npz`,
    good_action_vector: d.best_action_vector,
    bad_action_vector: d.worst_action_vector,
    good_outcome_sharpe: d.best_subsequent_sharpe,
    bad_outcome_sharpe: d.worst_subsequent_sharpe,
    confidence_score: round3(Math.min(1, 0.4 + d.sharpe_delta / 4)),
  }));
}

export function arenaExplanations(_runId: string): StepExplanation[] {
  const tags = ["overbought", "oversold", "panic", "contagion", "low_confidence", "kill_switch_near"] as const;
  return arenaDivergences(_runId).map((d, i) => ({
    record_id: `${DEMO_ARENA_RUN_ID}-t${d.best_trajectory_id}-s${d.step_index}`,
    text:
      `At step ${d.step_index} the leading trajectory cut exposure while the lagging one added risk; ` +
      `the Sharpe gap widened by ${d.sharpe_delta.toFixed(2)} over the following window.`,
    tags: [tags[i % tags.length]],
  }));
}

export function arenaSummary(_runId: string): RunSummary {
  const divs = arenaDivergences(_runId);
  return {
    run_id: DEMO_ARENA_RUN_ID,
    narrative:
      `Across ${ARENA_TRAJECTORIES} Monte-Carlo trajectories of ${DEMO_TICKER}, the agent's policy ` +
      `separated cleanly at ${divs.length} pivotal divergences. The best trajectory preserved capital ` +
      `through the simulated drawdown by trimming exposure as cross-modal attention shifted from price to ` +
      `graph contagion signals; the worst added risk into the shock. Net: the learned uncertainty gate ` +
      `vetoed ${Math.round(ARENA_STEPS * 0.12)} of ${ARENA_STEPS} steps, concentrating risk-taking where ` +
      `confidence was highest.`,
    best_trajectory_id: 0,
    worst_trajectory_id: ARENA_TRAJECTORIES - 1,
    n_divergences: divs.length,
    n_pivotal_divergences: Math.max(1, divs.length - 2),
    summary_method: "template",
  };
}

export function startArena(): ArenaRunCreatedResponse {
  // Demo runs are pre-computed; hand back the canonical completed run.
  return { run_id: DEMO_ARENA_RUN_ID, status: "COMPLETED" };
}

// ── Mutable demo state (kill switch) ────────────────────────────────────────

let killSwitchState: KillSwitchState = "NORMAL";

export function killSwitch(): KillSwitchResponse {
  return { state: killSwitchState, set_at: new Date().toISOString() };
}

export function setKillSwitch(state: KillSwitchState): KillSwitchResponse {
  killSwitchState = state;
  return { state, set_at: new Date().toISOString() };
}

export function currentKillSwitch(): KillSwitchState {
  return killSwitchState;
}
