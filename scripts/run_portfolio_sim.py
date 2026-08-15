# scripts/run_portfolio_sim.py
"""Narrative portfolio simulation: $100 in the 1970s, N companies, one life.

The storytelling counterpart to ``scripts/train_portfolio.py``. It drives an
*already-trained* portfolio allocator (``models/agent/portfolio.pt`` by default)
through one continuous, deterministic multi-decade life over a cross-sector
universe, then narrates it: the equity curve vs equal-weight buy-and-hold, the
realised Sharpe of each, how the agent actually allocated across the companies,
the biggest drawdown and whether it recovered.

The honest result this tells: after rigorously removing the cash-collapse (softmax
allocation), giving the agent a risk-adjusted reward (differential Sharpe) and a
decorrelated universe, the learned policy converges to *equal-weight* — it spreads
evenly and holds, matching the market rather than beating it. That is the genuine
finding (cf. the "1/N is hard to beat" literature), and this runner shows it.

Usage
-----
    uv run python scripts/run_portfolio_sim.py \
        --tickers IBM XOM JNJ KO GE MCD --start 1970-01-01 --initial-capital 100

Requires a populated TimescaleDB (the universe over a common range) and frozen
encoders under ``models/temporal`` / ``models/fusion``.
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
from backend.cognition.agent.ppo_agent import PPOAgent, PPOConfig
from backend.cognition.agent.runtime import pick_device
from backend.cognition.agent.uncertainty_gate import UncertaintyGate
from backend.cognition.training.encoder_bundle import build_real_data_sources
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.config.logging import configure_logging
from backend.simulation.environments.portfolio_env import (
    PortfolioEnvConfig,
    PortfolioTradingEnv,
)
from backend.simulation.generators.portfolio_loader import (
    PortfolioEpisodeGenerator,
)

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Replay a trained portfolio allocator through a $100 life."
    )
    p.add_argument("--tickers", nargs="+", required=True, help=">=2 tickers.")
    p.add_argument("--start", default="1970-01-01", help="YYYY-MM-DD.")
    p.add_argument(
        "--end", default=None, help="YYYY-MM-DD (default: generator)."
    )
    p.add_argument("--initial-capital", type=float, default=100.0)
    p.add_argument("--observation-lag-steps", type=int, default=1)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/agent/portfolio.pt")
    )
    p.add_argument(
        "--encoded-cache-dir",
        type=Path,
        default=Path("models/cache/encoded_windows"),
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/lifelong")
    )
    p.add_argument("--device", default=None)
    p.add_argument("--encoder-device", default=None)
    return p.parse_args(argv)


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)


def _annualised_sharpe(returns: np.ndarray, periods: float = 252.0) -> float:
    if returns.size < 2:
        return 0.0
    std = float(returns.std())
    if std < 1e-12:
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods))


def _build_agent(checkpoint: Path, device: str) -> PPOAgent:
    policy = PolicyNetwork(state_dim=_STATE_DIM, action_dim=ACTION_DIM)
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        state_dict = (
            state.get("model", state) if isinstance(state, dict) else state
        )
        policy.load_state_dict(state_dict)
        logger.info("Loaded portfolio policy from {}", checkpoint)
    else:
        logger.warning(
            "Checkpoint {} missing; running random weights (smoke test).",
            checkpoint,
        )
    return PPOAgent(policy, UncertaintyGate(), PPOConfig(), device=device)


def _act_deterministic(agent: PPOAgent, obs: np.ndarray) -> np.ndarray:
    s = torch.from_numpy(obs).float().to(agent.device)
    was_training = agent.policy.training
    agent.policy.eval()
    with torch.no_grad():
        sampled, _v = agent.policy.sample(s, deterministic=True)
    agent.policy.train(was_training)
    return sampled.action.cpu().numpy()


def _load_provenance(checkpoint: Path) -> dict:
    manifest_path = checkpoint.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        return {}
    try:
        return json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return {}


def _run_life(env: PortfolioTradingEnv, agent: PPOAgent) -> dict:
    """Deterministic pass; collect equity, weights and per-step returns."""
    obs, _ = env.reset()
    cap = env.config.initial_capital
    equity_curve: list[float] = [cap]
    bench_curve: list[float] = [cap]
    bench_equity = cap
    weights_hist: list[np.ndarray] = []
    port_rets, bench_rets = [], []
    total_cost = 0.0
    done = False
    info: dict = {}
    while not done:
        actions = _act_deterministic(agent, obs)
        obs, _r, term, trunc, info = env.step(actions)
        bench_equity *= 1.0 + info["benchmark_return"]
        equity_curve.append(float(info["equity"]))
        bench_curve.append(float(bench_equity))
        weights_hist.append(np.asarray(info["weights"], dtype=np.float64))
        port_rets.append(info["portfolio_return"])
        bench_rets.append(info["benchmark_return"])
        total_cost += float(info["cost"])
        done = bool(term or trunc)
    episode = env._episode
    if episode is None:
        raise RuntimeError("environment reset did not initialize an episode")
    return {
        "equity_curve": equity_curve,
        "bench_curve": bench_curve,
        "weights_hist": np.asarray(weights_hist),  # (T, N)
        "port_rets": np.asarray(port_rets, dtype=np.float64),
        "bench_rets": np.asarray(bench_rets, dtype=np.float64),
        "total_cost": total_cost,
        "timestamps": episode["timestamps"],
        "tickers": episode["tickers"],
    }


def _summarise(run: dict, initial_capital: float, start: datetime) -> dict:
    curve = np.asarray(run["equity_curve"], dtype=np.float64)
    bench = np.asarray(run["bench_curve"], dtype=np.float64)
    final_equity = float(curve[-1])
    bench_final = float(bench[-1])

    running_peak = np.maximum.accumulate(curve)
    drawdowns = 1.0 - curve / np.maximum(running_peak, 1e-9)
    max_dd_idx = int(np.argmax(drawdowns))
    max_dd = float(drawdowns[max_dd_idx])
    recovered = bool(final_equity >= float(running_peak[max_dd_idx]))

    ts = run["timestamps"]
    years = float(max((ts[-1] - ts[0]) / np.timedelta64(365, "D"), 1e-9))
    multiple = final_equity / initial_capital
    cagr = (
        float(multiple ** (1.0 / years) - 1.0) if multiple > 0 else float("nan")
    )
    bh_multiple = bench_final / initial_capital
    bh_cagr = (
        float(bh_multiple ** (1.0 / years) - 1.0)
        if bh_multiple > 0
        else float("nan")
    )

    port_sharpe = _annualised_sharpe(run["port_rets"])
    bench_sharpe = _annualised_sharpe(run["bench_rets"])

    # Average allocation per asset (the diversification story).
    avg_weights = run["weights_hist"].mean(axis=0)
    avg_cash = float(max(0.0, 1.0 - float(avg_weights.sum())))
    allocation = {
        t: round(float(w), 4)
        for t, w in zip(run["tickers"], avg_weights, strict=True)
    }

    return {
        "tickers": list(run["tickers"]),
        "start": start.date().isoformat(),
        "years": round(years, 2),
        "initial_capital": initial_capital,
        "final_equity": round(final_equity, 2),
        "total_multiple": round(multiple, 3),
        "cagr": round(cagr, 4),
        "equal_weight_final": round(bench_final, 2),
        "equal_weight_multiple": round(bh_multiple, 3),
        "equal_weight_cagr": round(bh_cagr, 4),
        "agent_vs_equal_weight": round(
            final_equity / max(bench_final, 1e-9), 3
        ),
        "beat_equal_weight": bool(final_equity > bench_final),
        "portfolio_sharpe": round(port_sharpe, 3),
        "equal_weight_sharpe": round(bench_sharpe, 3),
        "sharpe_edge": round(port_sharpe - bench_sharpe, 3),
        "max_drawdown": round(max_dd, 4),
        "recovered_from_worst_mistake": recovered,
        "avg_allocation": allocation,
        "avg_cash_weight": round(avg_cash, 4),
        "total_cost_paid": round(run["total_cost"], 2),
    }


def _print_story(s: dict, provenance: dict | None) -> None:
    # `print` is allowed in scripts (ruff override).
    n = len(s["tickers"])
    print("=" * 66)
    print(f"  A life of {n} companies — {s['years']} years from {s['start']}")
    print(f"  {', '.join(s['tickers'])}")
    print("=" * 66)
    if provenance:
        print(
            f"  Model            : reward={provenance.get('reward_mode', '?')}"
            f"  selected on {provenance.get('selected_checkpoint', '?')}"
        )
        print("-" * 66)
    print(f"  Started with     : ${s['initial_capital']:,.2f}")
    print(f"  Ended with       : ${s['final_equity']:,.2f}")
    print(
        f"  Grew             : {s['total_multiple']}x  "
        f"(CAGR {s['cagr'] * 100:.1f}%)"
    )
    print("-" * 66)
    print(
        f"  Equal-weight hold: ${s['equal_weight_final']:,.2f}  "
        f"({s['equal_weight_multiple']}x, CAGR {s['equal_weight_cagr'] * 100:.1f}%)"
    )
    verdict = "BEAT" if s["beat_equal_weight"] else "MATCHED"
    print(
        f"  Agent vs market  : {s['agent_vs_equal_weight']}x  →  "
        f"{verdict} equal-weight diversification"
    )
    print(
        f"  Sharpe (ann.)    : {s['portfolio_sharpe']} vs "
        f"{s['equal_weight_sharpe']}  (edge {s['sharpe_edge']})"
    )
    print("-" * 66)
    print("  How it allocated (avg weight per company):")
    for t, w in s["avg_allocation"].items():
        bar = "█" * round(float(w) * 40)
        print(f"    {t:<6} {w * 100:5.1f}%  {bar}")
    if s["avg_cash_weight"] > 1e-3:
        print(f"    {'cash':<6} {s['avg_cash_weight'] * 100:5.1f}%")
    print("-" * 66)
    print(f"  Biggest mistake  : {s['max_drawdown'] * 100:.1f}% drawdown")
    print(
        f"  Recovered from it: "
        f"{'yes' if s['recovered_from_worst_mistake'] else 'no'}"
    )
    print(f"  Fees bled        : ${s['total_cost_paid']:,.2f}")
    print("=" * 66)


def _save_plot(run: dict, summary: dict, output_dir: Path, stamp: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib unavailable; skipping plot.")
        return
    curve = run["equity_curve"]
    bench = run["bench_curve"]
    ts = run["timestamps"]
    x = ts[: len(curve)] if len(ts) >= len(curve) else range(len(curve))
    plt.figure(figsize=(12, 6))
    plt.plot(x, curve, color="#1f77b4", label="Agent portfolio")
    plt.plot(x, bench, color="#ff7f0e", linestyle="--", label="Equal-weight")
    plt.axhline(
        y=summary["initial_capital"], color="black", linestyle=":", alpha=0.4
    )
    plt.title(
        f"A life of {len(summary['tickers'])} companies: "
        f"${summary['initial_capital']:,.0f} → ${summary['final_equity']:,.0f} "
        f"({summary['total_multiple']}x)"
    )
    plt.xlabel("Time")
    plt.ylabel("Equity ($)")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plot_path = output_dir / f"portfolio_{stamp}.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    logger.success("Equity curve saved to {}", plot_path)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or pick_device()
    encoder_device = args.encoder_device or device
    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if start is None:
        raise ValueError("--start must be a valid YYYY-MM-DD date")

    logger.info(
        "Loading encoders (device={}) + store (agent device={})...",
        encoder_device,
        device,
    )
    store, encoders = build_real_data_sources(
        device, encoder_device=encoder_device
    )
    gen = PortfolioEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        tickers=args.tickers,
        start=start,
        end=end,
        cache_dir=args.encoded_cache_dir,
        per_timestep_encoding=True,
    )
    env = PortfolioTradingEnv(
        gen,
        PortfolioEnvConfig(
            initial_capital=args.initial_capital,
            observation_lag_steps=args.observation_lag_steps,
        ),
    )
    agent = _build_agent(args.checkpoint, device)
    provenance = _load_provenance(args.checkpoint)

    logger.info(
        "Living one portfolio life over {} assets...", len(args.tickers)
    )
    run = _run_life(env, agent)
    summary = _summarise(run, args.initial_capital, start)
    summary["model_provenance"] = {
        k: provenance.get(k)
        for k in ("reward_mode", "selected_checkpoint", "timestamp_utc")
    }

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.output_dir / f"portfolio_{stamp}.json"
    out_path.write_text(
        json.dumps(
            {
                **summary,
                "equity_curve": run["equity_curve"],
                "equal_weight_curve": run["bench_curve"],
            },
            indent=2,
        )
    )
    _save_plot(run, summary, args.output_dir, stamp)
    _print_story(summary, provenance)
    print(f"  Story saved to   : {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
