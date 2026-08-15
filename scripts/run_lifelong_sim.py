# scripts/run_lifelong_sim.py
"""Narrative lifelong simulation: $100 in the 1970s, one company, one life.

This drives an *already-trained* agent (``models/agent/final.pt`` by default)
through a single continuous life on one ticker that existed decades ago, starting
from a tiny stake. It is the storytelling counterpart to lifelong *training*
(``scripts/train_agent.py --lifelong``): same env, same single-ticker lifelong
generator, but here we replay one deterministic life and narrate it — the equity
curve across the decades, the biggest mistake (max drawdown) and whether it
recovered, and how often the agent *doubted* (held to cash under uncertainty).

The data-appearance "doubt" handicap is the env's ``observation_lag_steps`` (the
agent perceives the market_state N bars late while PnL settles on the true
price). A live wall-clock deliberation budget is also available
(``--deliberation-ms``) but is off by default here because a multi-decade daily
life is thousands of steps — the budget belongs in the live loop
(``Settings.AGENT_DELIBERATION_MS``), where each decision is real-time.

Usage
-----
    uv run python scripts/run_lifelong_sim.py --ticker IBM --start 1970-01-01 \
        --initial-capital 100

Requires a populated TimescaleDB (``make backfill-yfinance`` for the ticker, in
the era) and frozen encoders under ``models/temporal`` / ``models/fusion``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent
from backend.cognition.agent.runtime import pick_device
from backend.cognition.agent.uncertainty_gate import (
    UncertaintyGate,
    UncertaintyGateConfig,
)
from backend.cognition.training.encoder_bundle import build_real_data_sources
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.config.logging import configure_logging
from backend.simulation.environments.base_env import EnvConfig, LuminaTradingEnv
from backend.simulation.generators.scenario_loader import (
    HistoricalEpisodeGenerator,
)

_AGENT_STATE_DIM = NEXUS_OUTPUT_DIM + 4  # 256 market_state + 4 portfolio


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay one trained agent through a single $100 life.",
    )
    parser.add_argument("--ticker", required=True, help="e.g. IBM")
    parser.add_argument(
        "--start",
        default="1970-01-01",
        help="Life start date, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Life end date, YYYY-MM-DD. Defaults to the generator default.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=100.0,
        help="Starting stake (the story uses 100).",
    )
    parser.add_argument(
        "--observation-lag-steps",
        type=int,
        default=1,
        help="Data-appearance delay in bars (the 'doubt' handicap).",
    )
    parser.add_argument(
        "--deliberation-ms",
        type=float,
        default=0.0,
        help=(
            "Wall-clock thinking budget per step. 0 (default) uses single-shot "
            "act(); a multi-decade daily life has thousands of steps, so prefer "
            "the env observation lag here and reserve deliberation for the live "
            "loop."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/agent/final.pt"),
        help="Policy checkpoint to load.",
    )
    parser.add_argument(
        "--encoded-cache-dir",
        type=Path,
        default=Path("models/cache/encoded_windows"),
        help="Encoded-window cache directory (speeds up the per-bar encode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lifelong"),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Force 'cuda' or 'cpu'. Defaults to an auto CUDA probe.",
    )
    parser.add_argument(
        "--encoder-device",
        default=None,
        help=(
            "Device for the frozen encoders, e.g. 'cpu' to keep them off the "
            "GPU. Defaults to the agent device."
        ),
    )
    parser.add_argument(
        "--uncertainty-threshold",
        type=float,
        default=None,
        help=(
            "Override the uncertainty gate's high (engage) threshold. The "
            "default (0.85) rarely fires for a confident policy, so the agent "
            "never 'doubts'. Lower it (e.g. 0.3) to make the gate engage; the "
            "run reports the actual uncertainty distribution so you can pick a "
            "sensible value."
        ),
    )
    return parser.parse_args(argv)


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)


def _build_agent(
    checkpoint: Path, device: str, uncertainty_threshold: float | None = None
) -> PPOAgent:
    policy = PolicyNetwork(state_dim=_AGENT_STATE_DIM, action_dim=ACTION_DIM)
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        state_dict = (
            state.get("model", state) if isinstance(state, dict) else state
        )
        policy.load_state_dict(state_dict)
        logger.info("Loaded policy from {}", checkpoint)
    else:
        logger.warning(
            "Checkpoint {} missing; running with random weights (smoke test).",
            checkpoint,
        )
    gate_config = UncertaintyGateConfig()
    if uncertainty_threshold is not None:
        # Lower the engage threshold so the gate can actually 'doubt'; keep the
        # release threshold below it (hysteresis) so it doesn't chatter.
        gate_config.threshold_high = uncertainty_threshold
        gate_config.threshold_low = min(
            gate_config.threshold_low, 0.5 * uncertainty_threshold
        )
    return PPOAgent(
        policy=policy,
        uncertainty_gate=UncertaintyGate(gate_config),
        device=device,
    )


def _load_provenance(checkpoint: Path) -> dict:
    """Read the training manifest sitting next to the checkpoint, if any.

    Surfaces *which* model is telling the story — a model trained broadly
    (``data_mode: historical``) narrates this life out-of-sample, whereas a
    ``lifelong`` model has memorised this exact path (overfit). Either way the
    reader should know."""
    manifest_path = checkpoint.parent / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        return json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return {}


def _run_life(env: LuminaTradingEnv, agent: PPOAgent, deliberation_ms: float):
    """Step the agent through the whole life, collecting a per-step record."""
    obs, _ = env.reset()
    equity_curve: list[float] = [env.config.initial_capital]
    uncertainties: list[float] = []
    doubt_steps = 0
    total_cost = 0.0
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        if deliberation_ms > 0.0:
            action, _lp, _v, unc, vetoed = agent.deliberate(
                obs, budget_ms=deliberation_ms, deterministic=True
            )
        else:
            action, _lp, _v, unc, vetoed = agent.act(obs, deterministic=True)
        obs, _reward, terminated, truncated, info = env.step(np.asarray(action))
        equity_curve.append(float(info["equity"]))
        uncertainties.append(float(unc))
        total_cost += float(info.get("cost", 0.0))
        doubt_steps += int(bool(vetoed))
        steps += 1
    episode = env._episode
    if episode is None:
        raise RuntimeError("environment reset did not initialize an episode")
    # The lifelong episode's full close series (for the buy-and-hold benchmark).
    prices = np.asarray(episode["prices"], dtype=np.float64)
    return {
        "equity_curve": equity_curve,
        "uncertainties": uncertainties,
        "doubt_steps": doubt_steps,
        "total_cost": total_cost,
        "steps": steps,
        "n_trades": int(info.get("n_trades", 0)),
        "timestamps": episode["timestamps"],
        "prices": prices,
    }


def _summarise(
    run: dict, initial_capital: float, ticker: str, start: datetime
) -> dict:
    curve = np.asarray(run["equity_curve"], dtype=np.float64)
    final_equity = float(curve[-1])
    # Max drawdown and the running peak it fell from (the "biggest mistake").
    running_peak = np.maximum.accumulate(curve)
    drawdowns = 1.0 - curve / np.maximum(running_peak, 1e-9)
    max_dd_idx = int(np.argmax(drawdowns))
    max_dd = float(drawdowns[max_dd_idx])
    peak_before_mistake = float(running_peak[max_dd_idx])
    recovered = bool(final_equity >= peak_before_mistake)
    # Years spanned, from the episode timestamps.
    ts = run["timestamps"]
    years = max((ts[-1] - ts[0]) / np.timedelta64(365, "D"), 1e-9)
    years = float(years)
    multiple = final_equity / initial_capital
    cagr = (
        float(multiple ** (1.0 / years) - 1.0) if multiple > 0 else float("nan")
    )

    # --- Buy-and-hold benchmark over the same window (price only) ----------
    prices = run["prices"]
    bh_multiple = (
        float(prices[-1] / prices[0]) if prices[0] > 0 else float("nan")
    )
    bh_final = initial_capital * bh_multiple
    bh_cagr = (
        float(bh_multiple ** (1.0 / years) - 1.0)
        if bh_multiple > 0
        else float("nan")
    )
    vs_hold = final_equity / bh_final if bh_final > 0 else float("nan")

    # --- Turnover / cost ---------------------------------------------------
    steps = max(run["steps"], 1)
    n_trades = run["n_trades"]
    trades_per_year = n_trades / years
    pct_days_traded = 100.0 * n_trades / steps
    total_cost = run["total_cost"]
    cost_pct_final = 100.0 * total_cost / max(final_equity, 1e-9)

    # --- Uncertainty distribution (why it did or didn't doubt) ------------
    unc = np.asarray(run["uncertainties"], dtype=np.float64)
    unc_stats = {
        "mean": float(np.mean(unc)) if unc.size else 0.0,
        "p50": float(np.percentile(unc, 50)) if unc.size else 0.0,
        "p95": float(np.percentile(unc, 95)) if unc.size else 0.0,
        "max": float(np.max(unc)) if unc.size else 0.0,
    }

    return {
        "ticker": ticker,
        "start": start.date().isoformat(),
        "years": round(years, 2),
        "initial_capital": initial_capital,
        "final_equity": round(final_equity, 2),
        "total_multiple": round(multiple, 3),
        "cagr": round(cagr, 4),
        "buy_and_hold_final": round(bh_final, 2),
        "buy_and_hold_multiple": round(bh_multiple, 3),
        "buy_and_hold_cagr": round(bh_cagr, 4),
        "agent_vs_hold": round(vs_hold, 3),
        "beat_buy_and_hold": bool(final_equity > bh_final),
        "beat_cash": bool(final_equity > initial_capital),
        "max_drawdown": round(max_dd, 4),
        "recovered_from_worst_mistake": recovered,
        "n_trades": n_trades,
        "trades_per_year": round(trades_per_year, 1),
        "pct_days_traded": round(pct_days_traded, 1),
        "total_cost_paid": round(total_cost, 2),
        "cost_pct_of_final_equity": round(cost_pct_final, 1),
        "doubt_steps": run["doubt_steps"],
        "total_steps": run["steps"],
        "uncertainty": {k: round(v, 4) for k, v in unc_stats.items()},
    }


def _print_story(s: dict, provenance: dict | None = None) -> None:
    # `print` is allowed in scripts (ruff override).
    u = s["uncertainty"]
    print("=" * 64)
    print(f"  A life of {s['ticker']} — {s['years']} years from {s['start']}")
    print("=" * 64)
    if provenance:
        mode = provenance.get("data_mode", "unknown")
        note = (
            "OVERFIT: memorised this exact path"
            if provenance.get("lifelong")
            else "out-of-sample: model never saw this life in training"
        )
        print(f"  Model            : data_mode={mode}  ({note})")
        print("-" * 64)
    print(f"  Started with     : ${s['initial_capital']:,.2f}")
    print(f"  Ended with       : ${s['final_equity']:,.2f}")
    print(
        f"  Grew             : {s['total_multiple']}x  (CAGR {s['cagr'] * 100:.1f}%)"
    )
    print("-" * 64)
    print(
        f"  Buy & hold       : ${s['buy_and_hold_final']:,.2f}  "
        f"({s['buy_and_hold_multiple']}x, CAGR {s['buy_and_hold_cagr'] * 100:.1f}%)"
    )
    verdict = "BEAT" if s["beat_buy_and_hold"] else "LOST to"
    print(
        f"  Agent vs hold    : {s['agent_vs_hold']}x  →  {verdict} buy-and-hold"
    )
    print("-" * 64)
    print(
        f"  Trades taken     : {s['n_trades']}  "
        f"({s['trades_per_year']}/yr, {s['pct_days_traded']}% of days)"
    )
    print(
        f"  Fees bled        : ${s['total_cost_paid']:,.2f}  "
        f"({s['cost_pct_of_final_equity']}% of final equity)"
    )
    print(f"  Biggest mistake  : {s['max_drawdown'] * 100:.1f}% drawdown")
    print(
        f"  Recovered from it: {'yes' if s['recovered_from_worst_mistake'] else 'no'}"
    )
    print(
        f"  Doubted (held)   : {s['doubt_steps']} of {s['total_steps']} steps"
    )
    print(
        f"  Uncertainty      : mean={u['mean']} p95={u['p95']} max={u['max']}"
    )
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or pick_device()
    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if start is None:
        raise ValueError("--start must be a valid YYYY-MM-DD date")

    encoder_device = args.encoder_device or device
    logger.info(
        "Loading encoders (device={}) + Timescale store (agent device={})...",
        encoder_device,
        device,
    )
    store, encoders = build_real_data_sources(
        device, encoder_device=encoder_device
    )

    gen = HistoricalEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        start=start,
        end=end,
        freq="1d",
        tickers=[args.ticker],
        cache_dir=args.encoded_cache_dir,
        per_timestep_encoding=True,
        lifelong=True,
        allow_synthetic_fallback=False,
    )
    env = LuminaTradingEnv(
        gen,
        EnvConfig(
            safety_mode="project",
            initial_capital=args.initial_capital,
            observation_lag_steps=args.observation_lag_steps,
            terminate_on_max_drawdown=False,
        ),
    )
    agent = _build_agent(args.checkpoint, device, args.uncertainty_threshold)
    provenance = _load_provenance(args.checkpoint)

    logger.info("Living the life of {}...", args.ticker)
    run = _run_life(env, agent, args.deliberation_ms)
    summary = _summarise(run, args.initial_capital, args.ticker, start)
    summary["model_provenance"] = {
        k: provenance.get(k)
        for k in ("data_mode", "lifelong", "timestamp_utc", "git_commit")
    }

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.output_dir / f"lifelong_{args.ticker}_{stamp}.json"
    out_path.write_text(
        json.dumps({**summary, "equity_curve": run["equity_curve"]}, indent=2)
    )
    _save_equity_plot(run, summary, args.output_dir, args.ticker, stamp)
    _print_story(summary, provenance)
    print(f"  Story saved to   : {out_path}")

    # --- Capital-handoff hook (deferred: second company after a decade) -----
    # At start + 10y one could split off a tranche of `run["equity_curve"]` here
    # to seed a second single-asset life and combine the two — left out this
    # iteration (single ticker only). See the plan's "Out of scope" note.
    return 0


def _save_equity_plot(
    run: dict, summary: dict, output_dir: Path, ticker: str, stamp: str
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib unavailable; skipping equity plot.")
        return
    curve = run["equity_curve"]
    ts = run["timestamps"]
    x = ts[: len(curve)] if len(ts) >= len(curve) else range(len(curve))
    plt.figure(figsize=(12, 6))
    plt.plot(x, curve, color="#1f77b4")
    plt.axhline(
        y=summary["initial_capital"], color="black", linestyle="--", alpha=0.4
    )
    plt.title(
        f"A life of {ticker}: ${summary['initial_capital']:,.0f} → "
        f"${summary['final_equity']:,.0f} ({summary['total_multiple']}x)"
    )
    plt.xlabel("Time")
    plt.ylabel("Equity ($)")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plot_path = output_dir / f"lifelong_{ticker}_{stamp}.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    logger.success("Equity curve saved to {}", plot_path)


if __name__ == "__main__":
    sys.exit(main())
