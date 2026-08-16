# scripts/train_portfolio.py
"""Train a multi-asset portfolio allocator — diversification as a learnable edge.

PPO over :class:`PortfolioTradingEnv`, reusing the *existing* single-asset policy
applied per asset via ``PPOAgent.act_batch`` (assets are the batch dimension) and
``PPOAgent.update_from_rollout`` (shared portfolio reward per step). The objective
is benchmark-relative by default: beat equal-weight buy-and-hold of the N assets.

Usage
-----
    uv run python scripts/train_portfolio.py --tickers IBM XOM GE KO PG T \
        --start 1970-01-01 --updates 400

Requires a populated TimescaleDB (backfill the tickers over a common range) and
frozen encoders under ``models/temporal`` / ``models/fusion``.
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
        description="Train a multi-asset portfolio allocator (PPO)."
    )
    p.add_argument("--tickers", nargs="+", required=True, help=">=2 tickers.")
    p.add_argument("--start", default="1970-01-01", help="YYYY-MM-DD.")
    p.add_argument(
        "--end", default=None, help="YYYY-MM-DD (default: generator)."
    )
    p.add_argument("--initial-capital", type=float, default=100.0)
    p.add_argument("--updates", type=int, default=400, help="PPO updates.")
    p.add_argument("--steps-per-update", type=int, default=512)
    p.add_argument("--turnover-penalty", type=float, default=0.0)
    p.add_argument(
        "--reward-mode",
        choices=["excess_return", "differential_sharpe"],
        default="differential_sharpe",
        help="Risk-adjusted (differential Sharpe) vs raw excess return.",
    )
    p.add_argument(
        "--raw-reward",
        action="store_true",
        help="Reward raw portfolio return instead of excess over equal-weight.",
    )
    p.add_argument("--observation-lag-steps", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--encoder-device", default=None)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/agent/portfolio.pt")
    )
    p.add_argument(
        "--encoded-cache-dir",
        type=Path,
        default=Path("models/cache/encoded_windows"),
    )
    return p.parse_args(argv)


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)


def _act_deterministic(agent: PPOAgent, obs: np.ndarray) -> np.ndarray:
    """Deterministic batched action (policy mode, no dropout) for evaluation."""
    s = torch.from_numpy(obs).float().to(agent.device)
    was_training = agent.policy.training
    agent.policy.eval()
    with torch.no_grad():
        sampled, _v = agent.policy.sample(s, deterministic=True)
    agent.policy.train(was_training)
    return sampled.action.cpu().numpy()


def _annualised_sharpe(returns: np.ndarray, periods: float = 252.0) -> float:
    """Annualised Sharpe of a per-step return series (0 if degenerate)."""
    if returns.size < 2:
        return 0.0
    std = float(returns.std())
    if std < 1e-12:
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods))


def _evaluate(env: PortfolioTradingEnv, agent: PPOAgent) -> dict:
    """Deterministic pass through the life; portfolio vs equal-weight hold."""
    obs, _ = env.reset()
    bench_equity = env.config.initial_capital
    max_weights, cash_weights = [], []
    port_rets, bench_rets = [], []
    done = False
    info: dict = {}
    while not done:
        actions = _act_deterministic(agent, obs)
        obs, _r, term, trunc, info = env.step(actions)
        bench_equity *= 1.0 + info["benchmark_return"]
        max_weights.append(float(np.max(info["weights"])))
        cash_weights.append(info["cash_weight"])
        port_rets.append(info["portfolio_return"])
        bench_rets.append(info["benchmark_return"])
        done = bool(term or trunc)
    final_equity = float(info["equity"])
    cap = env.config.initial_capital
    port_sharpe = _annualised_sharpe(np.asarray(port_rets, dtype=np.float64))
    bench_sharpe = _annualised_sharpe(np.asarray(bench_rets, dtype=np.float64))
    return {
        "final_equity": round(final_equity, 2),
        "portfolio_multiple": round(final_equity / cap, 3),
        "equal_weight_final": round(bench_equity, 2),
        "equal_weight_multiple": round(bench_equity / cap, 3),
        "beat_equal_weight": bool(final_equity > bench_equity),
        "excess_multiple": round(final_equity / max(bench_equity, 1e-9), 3),
        "portfolio_sharpe": round(port_sharpe, 3),
        "equal_weight_sharpe": round(bench_sharpe, 3),
        "sharpe_excess": round(port_sharpe - bench_sharpe, 3),
        "avg_top_weight": round(float(np.mean(max_weights)), 3),
        "avg_cash_weight": round(float(np.mean(cash_weights)), 3),
    }


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    device = args.device or pick_device()
    encoder_device = args.encoder_device or device
    logger.info(
        "Portfolio training: {} tickers, device={}, encoder_device={}",
        len(args.tickers),
        device,
        encoder_device,
    )
    store, encoders = build_real_data_sources(
        device, encoder_device=encoder_device
    )

    gen = PortfolioEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        tickers=args.tickers,
        start=_parse_date(args.start),
        end=_parse_date(args.end),
        cache_dir=args.encoded_cache_dir,
        per_timestep_encoding=True,
    )
    env = PortfolioTradingEnv(
        gen,
        PortfolioEnvConfig(
            initial_capital=args.initial_capital,
            benchmark_relative_reward=not args.raw_reward,
            reward_mode=args.reward_mode,
            turnover_penalty_coef=args.turnover_penalty,
            observation_lag_steps=args.observation_lag_steps,
        ),
    )
    policy = PolicyNetwork(state_dim=_STATE_DIM, action_dim=ACTION_DIM)
    agent = PPOAgent(policy, UncertaintyGate(), PPOConfig(), device=device)

    logger.info("Building the aligned portfolio episode + warming up...")
    obs, _ = env.reset()
    n_assets = obs.shape[0]
    logger.info("Training over {} assets...", n_assets)

    # Select on the objective we actually optimise: the risk-adjusted Sharpe
    # edge over equal-weight for the DSR reward, else terminal-wealth excess.
    select_key = (
        "sharpe_excess"
        if args.reward_mode == "differential_sharpe"
        else "excess_multiple"
    )
    best_score = -float("inf")
    best_eval: dict | None = None
    best_state: dict | None = None

    for upd in range(1, args.updates + 1):
        s_buf, a_buf, lp_buf, v_buf, r_buf, d_buf = [], [], [], [], [], []
        for _ in range(args.steps_per_update):
            actions, log_probs, values, _u, _v = agent.act_batch(
                obs, apply_gate=False
            )
            next_obs, reward_vec, term, trunc, _info = env.step(actions)
            done = bool(term or trunc)
            s_buf.append(obs)
            a_buf.append(actions)
            lp_buf.append(log_probs)
            v_buf.append(values)
            r_buf.append(reward_vec)
            d_buf.append(np.full(n_assets, float(done), dtype=np.float32))
            obs = next_obs
            if done:
                obs, _ = env.reset()
        last_values = agent.value_batch(obs)
        metrics = agent.update_from_rollout(
            states=np.asarray(s_buf, dtype=np.float32),
            actions=np.asarray(a_buf, dtype=np.float32),
            log_probs=np.asarray(lp_buf, dtype=np.float32),
            values=np.asarray(v_buf, dtype=np.float32),
            rewards=np.asarray(r_buf, dtype=np.float32),
            dones=np.asarray(d_buf, dtype=np.float32),
            last_values=last_values,
        )
        if upd % 20 == 0 or upd == args.updates:
            ev = _evaluate(env, agent)
            obs, _ = (
                env.reset()
            )  # eval consumed the env; restart training stream
            if ev[select_key] > best_score:
                best_score = ev[select_key]
                best_eval = ev
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in policy.state_dict().items()
                }
            logger.info(
                "upd {}/{}: portfolio {}x vs eq-weight {}x (excess {}x) | "
                "Sharpe {} vs {} (edge {}) | top_w={} cash={} kl={:.3f}",
                upd,
                args.updates,
                ev["portfolio_multiple"],
                ev["equal_weight_multiple"],
                ev["excess_multiple"],
                ev["portfolio_sharpe"],
                ev["equal_weight_sharpe"],
                ev["sharpe_excess"],
                ev["avg_top_weight"],
                ev["avg_cash_weight"],
                metrics.get("kl", 0.0),
            )

    # Ship the *best* policy seen during training (by the selection objective),
    # not the last one — PPO oscillates and the final update is often degraded.
    if best_state is not None:
        policy.load_state_dict(best_state)
        summary = best_eval if best_eval is not None else _evaluate(env, agent)
        logger.info(
            "Restored best checkpoint ({}={}) over last update.",
            select_key,
            best_score,
        )
    else:
        summary = _evaluate(env, agent)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.checkpoint)
    manifest = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "kind": "portfolio",
        "tickers": list(args.tickers),
        "start": args.start,
        "end": args.end,
        "initial_capital": args.initial_capital,
        "benchmark_relative_reward": not args.raw_reward,
        "reward_mode": args.reward_mode,
        "turnover_penalty_coef": args.turnover_penalty,
        "allocation": env.config.allocation,
        "softmax_temperature": env.config.softmax_temperature,
        "long_only": env.config.long_only,
        "updates": args.updates,
        "selected_checkpoint": select_key,
        "result": summary,
    }
    args.checkpoint.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    # `print` is allowed in scripts (ruff override).
    print("=" * 60)
    print(f"  Portfolio of {len(args.tickers)}: {', '.join(args.tickers)}")
    print("=" * 60)
    print(f"  Started with     : ${args.initial_capital:,.2f}")
    print(
        f"  Portfolio ended  : ${summary['final_equity']:,.2f}  "
        f"({summary['portfolio_multiple']}x)"
    )
    print(
        f"  Equal-weight hold: ${summary['equal_weight_final']:,.2f}  "
        f"({summary['equal_weight_multiple']}x)"
    )
    verdict = "BEAT" if summary["beat_equal_weight"] else "LOST to"
    print(
        f"  Excess           : {summary['excess_multiple']}x  →  "
        f"{verdict} equal-weight diversification"
    )
    print(
        f"  Sharpe (ann.)    : {summary['portfolio_sharpe']} vs "
        f"{summary['equal_weight_sharpe']}  (edge {summary['sharpe_excess']})"
    )
    print(
        f"  Avg top weight   : {summary['avg_top_weight']}  "
        f"(cash {summary['avg_cash_weight']})"
    )
    print(f"  Checkpoint       : {args.checkpoint}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
