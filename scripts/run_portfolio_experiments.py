# scripts/run_portfolio_experiments.py
"""Behavioural simulations for the portfolio model — what it *actually* does.

The single-life narrative (``run_portfolio_sim.py``) tells one story. This harness
instead probes the model's behaviour from several angles, each a controlled
experiment that isolates one facet, and emits article-ready artifacts (plots +
a findings table). It drives the *serving-path* :class:`PortfolioAllocator` (the
same code real inference uses), so what you see here is what the deployed model
would do.

Experiments
-----------
* ``rebalance``     — start the portfolio skewed and watch the model pull it back
  to equal-weight; contrast with buy-and-hold, whose winners dominate over time.
* ``crisis``        — replay historical crashes: model vs equal-weight vs a
  concentrated single-stock bet (drawdown + recovery).
* ``sensitivity``   — perturb the market-state inputs and measure how far the
  allocation moves; honestly tests "does the model react, or always go uniform?".
* ``generalization``— run the *same* model on different/unseen universes and
  sizes; the shared per-asset policy should diversify everywhere.

Usage
-----
    uv run python scripts/run_portfolio_experiments.py            # all
    uv run python scripts/run_portfolio_experiments.py --experiments sensitivity
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from backend.cognition.agent.portfolio_inference import PortfolioAllocator
from backend.cognition.agent.runtime import pick_device
from backend.cognition.training.encoder_bundle import build_real_data_sources
from backend.config.logging import configure_logging
from backend.simulation.generators.portfolio_loader import (
    PortfolioEpisodeGenerator,
)

_ALL = ("rebalance", "crisis", "sensitivity", "generalization")
_TRAINED_UNIVERSE = ["IBM", "XOM", "JNJ", "KO", "GE", "MCD"]

# Historical stress windows (only those overlapping the data are run).
_CRISES = {
    "1973-74 oil/bear": ("1973-10-01", "1975-06-30"),
    "2000 dotcom": ("2000-03-01", "2002-10-31"),
    "2008 GFC": ("2007-10-01", "2009-06-30"),
    "2020 COVID": ("2020-02-01", "2020-08-31"),
}


# ----------------------------------------------------------------------
# Core: a faithful portfolio simulation over an aligned episode.
# ----------------------------------------------------------------------
def _simulate(
    allocator: PortfolioAllocator | None,
    prices: np.ndarray,
    market_states: np.ndarray,
    *,
    initial_weights: np.ndarray | None = None,
    rebalance_every: int = 1,
    cost_bps: float = 3.0,
    observation_lag: int = 1,
    perturb: Callable[[np.ndarray], np.ndarray] | None = None,
    hold: bool = False,
) -> dict[str, Any]:
    """Walk the episode; return equity, realised weights and per-step returns.

    ``hold=True`` never rebalances (buy-and-hold of ``initial_weights``); the
    realised weights drift with prices. Otherwise the model sets target weights
    every ``rebalance_every`` steps via the allocator (the serving path).
    """
    n, t_total = prices.shape
    cap = 100.0
    equity = cap
    peak = cap
    weights = (
        np.full(n, 1.0 / n)
        if initial_weights is None
        else initial_weights.astype(np.float64).copy()
    )
    eq_curve = [equity]
    w_hist = [weights.copy()]
    port_rets: list[float] = []
    bench_rets: list[float] = []
    total_cost = 0.0

    for t in range(t_total - 1):
        if (not hold) and allocator is not None and (t % rebalance_every == 0):
            perceived = max(t - observation_lag, 0)
            ms = market_states[:, perceived, :]
            if perturb is not None:
                ms = perturb(ms)
            out = allocator.allocate(
                ms,
                current_weights=weights,
                equity_ratio=equity / cap,
                drawdown=1.0 - equity / max(peak, 1e-9),
                progress=t / max(t_total - 1, 1),
            )
            target = np.array(
                [out["weights"][tk] for tk in allocator.tickers],
                dtype=np.float64,
            )
            turnover = float(np.abs(target - weights).sum())
            cost = turnover * equity * cost_bps / 1e4
            total_cost += cost
            equity -= cost
            weights = target

        price_now = prices[:, t]
        ret = np.where(
            price_now > 0, (prices[:, t + 1] - price_now) / price_now, 0.0
        )
        port_ret = float(np.dot(weights, ret))
        equity *= 1.0 + port_ret
        peak = max(peak, equity)
        # Realised weights drift with differential returns (buy-and-hold within
        # a rebalance interval).
        value = weights * (1.0 + ret)
        total_value = value.sum()
        if total_value > 0:
            weights = value / total_value

        eq_curve.append(equity)
        w_hist.append(weights.copy())
        port_rets.append(port_ret)
        bench_rets.append(float(np.mean(ret)))

    return {
        "equity_curve": np.asarray(eq_curve),
        "weights_hist": np.asarray(w_hist),  # (T, N)
        "port_rets": np.asarray(port_rets),
        "bench_rets": np.asarray(bench_rets),
        "total_cost": total_cost,
    }


def _max_drawdown(curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(curve)
    return float(np.max(1.0 - curve / np.maximum(peak, 1e-9)))


def _annualised_sharpe(returns: np.ndarray, periods: float = 252.0) -> float:
    if returns.size < 2:
        return 0.0
    std = float(returns.std())
    return (
        0.0 if std < 1e-12 else float(returns.mean() / std * np.sqrt(periods))
    )


def _equal_weight_curve(
    bench_rets: np.ndarray, cap: float = 100.0
) -> np.ndarray:
    return cap * np.cumprod(np.concatenate([[1.0], 1.0 + bench_rets]))


# ----------------------------------------------------------------------
# Episode building (reuses the serving-aligned generator).
# ----------------------------------------------------------------------
def _build_episode(
    store: Any,
    encoders: dict,
    tickers: list[str],
    start: datetime | None,
    end: datetime | None,
    cache_dir: Path,
) -> dict[str, Any]:
    gen = PortfolioEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        tickers=tickers,
        start=start,
        end=end,
        cache_dir=cache_dir,
        per_timestep_encoding=True,
    )
    ep = next(iter(gen))
    return {
        "prices": np.asarray(ep["prices"], dtype=np.float64),
        "market_states": np.asarray(ep["market_states"], dtype=np.float32),
        "timestamps": np.asarray(ep["timestamps"]),
        "tickers": list(ep["tickers"]),
    }


# ----------------------------------------------------------------------
# Experiment 1: rebalancing signature.
# ----------------------------------------------------------------------
def _exp_rebalance(
    allocator: PortfolioAllocator, ep: dict, out_dir: Path
) -> dict:
    n = ep["prices"].shape[0]
    uniform = np.full(n, 1.0 / n)

    # Start 100% on one company; the model should pull back toward uniform.
    skewed0 = np.zeros(n)
    skewed0[0] = 1.0
    sim = _simulate(
        allocator, ep["prices"], ep["market_states"], initial_weights=skewed0
    )
    w = sim["weights_hist"]  # (T, N)
    l1_to_uniform = np.abs(w - uniform).sum(axis=1)  # (T,)
    # First index where realised weights are within 2% L1 of uniform.
    within = np.where(l1_to_uniform < 0.02)[0]
    converged_step = int(within[0]) if within.size else -1

    # Buy-and-hold of an initial equal split: winners come to dominate.
    hold = _simulate(
        None,
        ep["prices"],
        ep["market_states"],
        initial_weights=uniform,
        hold=True,
    )
    model_eq = _simulate(
        allocator, ep["prices"], ep["market_states"], initial_weights=uniform
    )
    hold_max_w = hold["weights_hist"].max(axis=1)
    model_max_w = model_eq["weights_hist"].max(axis=1)

    _plot_rebalance(ep, l1_to_uniform, hold_max_w, model_max_w, out_dir)
    return {
        "n_assets": n,
        "started_at_100pct_one_asset_l1": round(float(l1_to_uniform[0]), 3),
        "l1_after_first_rebalance": round(float(l1_to_uniform[1]), 3),
        "steps_to_within_2pct_of_uniform": converged_step,
        "buy_and_hold_final_max_weight": round(float(hold_max_w[-1]), 3),
        "model_final_max_weight": round(float(model_max_w[-1]), 3),
        "verdict": (
            "Model targets equal-weight and rebalances drift away; "
            "buy-and-hold lets the strongest company dominate "
            f"({hold_max_w[-1] * 100:.0f}% vs the model's "
            f"{model_max_w[-1] * 100:.0f}%)."
        ),
    }


# ----------------------------------------------------------------------
# Experiment 2: crisis stress tests.
# ----------------------------------------------------------------------
def _exp_crisis(allocator: PortfolioAllocator, ep: dict, out_dir: Path) -> dict:
    ts = ep["timestamps"].astype("datetime64[D]")
    results: dict[str, Any] = {}
    for name, (lo, hi) in _CRISES.items():
        lo_d = np.datetime64(lo)
        hi_d = np.datetime64(hi)
        idx = np.where((ts >= lo_d) & (ts <= hi_d))[0]
        if idx.size < 10:
            continue
        sl = slice(idx[0], idx[-1] + 1)
        prices = ep["prices"][:, sl]
        ms = ep["market_states"][:, sl, :]
        sim = _simulate(allocator, prices, ms, initial_weights=None)
        eq = sim["equity_curve"]
        bench = _equal_weight_curve(sim["bench_rets"])
        # Concentrated single-stock bets (buy-and-hold each asset alone).
        single_final = prices[:, -1] / np.where(
            prices[:, 0] > 0, prices[:, 0], 1
        )
        single_dd = [
            _max_drawdown(prices[i] / max(prices[i, 0], 1e-9))
            for i in range(prices.shape[0])
        ]
        results[name] = {
            "window": f"{lo}..{hi}",
            "model_return_pct": round((eq[-1] / eq[0] - 1) * 100, 1),
            "equal_weight_return_pct": round(
                (bench[-1] / bench[0] - 1) * 100, 1
            ),
            "model_max_drawdown_pct": round(_max_drawdown(eq) * 100, 1),
            "equal_weight_max_drawdown_pct": round(
                _max_drawdown(bench) * 100, 1
            ),
            "worst_single_stock_return_pct": round(
                (float(single_final.min()) - 1) * 100, 1
            ),
            "worst_single_stock_drawdown_pct": round(max(single_dd) * 100, 1),
        }
        _plot_crisis(ts[sl], eq, bench, name, out_dir)
    return results or {"note": "No crisis windows overlap the data range."}


# ----------------------------------------------------------------------
# Experiment 3: input-sensitivity probe.
# ----------------------------------------------------------------------
def _exp_sensitivity(
    allocator: PortfolioAllocator, ep: dict, out_dir: Path, n_samples: int = 40
) -> dict:
    ms_all = ep["market_states"]  # (N, T, 256)
    _n, t_total, _ = ms_all.shape
    rng = np.random.default_rng(0)
    sample_t = np.linspace(t_total // 10, t_total - 1, n_samples).astype(int)

    def _weights(ms: np.ndarray) -> np.ndarray:
        out = allocator.allocate(ms)
        return np.array([out["weights"][tk] for tk in allocator.tickers])

    perturbations: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "zero_all_inputs": lambda ms: np.zeros_like(ms),
        "gaussian_noise": lambda ms: (
            ms + rng.normal(0, 1.0, ms.shape).astype(np.float32)
        ),
        "amplify_asset0_x5": lambda ms: (
            ms * np.where(np.arange(ms.shape[0])[:, None] == 0, 5.0, 1.0)
        ),
        "shuffle_asset_rows": lambda ms: ms[rng.permutation(ms.shape[0])],
    }
    shifts: dict[str, list[float]] = {k: [] for k in perturbations}
    for t in sample_t:
        base = _weights(ms_all[:, t, :])
        for name, fn in perturbations.items():
            pert = _weights(fn(ms_all[:, t, :].copy()))
            shifts[name].append(float(np.abs(pert - base).sum()))

    summary: dict[str, Any] = {
        name: {
            "mean_l1_weight_shift": round(float(np.mean(v)), 4),
            "max_l1_weight_shift": round(float(np.max(v)), 4),
        }
        for name, v in shifts.items()
    }
    overall = float(np.mean([np.mean(v) for v in shifts.values()]))
    summary["interpretation"] = (
        "Allocation barely moves under any input perturbation "
        f"(mean L1 ~{overall:.3f} of max 2.0): the policy outputs ~uniform "
        "regardless of the market state — it does not key off cross-sectional "
        "signal. This is *why* it converges to equal-weight."
        if overall < 0.1
        else "Allocation responds to input perturbations: the policy does read "
        f"the market state (mean L1 ~{overall:.3f})."
    )
    _plot_sensitivity(summary, out_dir)
    return summary


# ----------------------------------------------------------------------
# Experiment 4: universe generalization.
# ----------------------------------------------------------------------
def _exp_generalization(
    checkpoint: Path,
    store: Any,
    encoders: dict,
    universes: dict[str, list[str]],
    start: datetime | None,
    end: datetime | None,
    cache_dir: Path,
    device: str,
    out_dir: Path,
    allow_random: bool = False,
) -> dict:
    results: dict[str, Any] = {}
    for name, tickers in universes.items():
        try:
            ep = _build_episode(store, encoders, tickers, start, end, cache_dir)
        except Exception as exc:  # report & skip missing data
            results[name] = {"error": str(exc)[:120]}
            continue
        alloc = PortfolioAllocator(
            checkpoint=checkpoint,
            tickers=ep["tickers"],
            device=device,
            allow_random=allow_random,
        )
        sim = _simulate(alloc, ep["prices"], ep["market_states"])
        eq = sim["equity_curve"]
        bench = _equal_weight_curve(sim["bench_rets"])
        w = sim["weights_hist"]
        dispersion = float(np.mean(w.max(axis=1) - w.min(axis=1)))
        results[name] = {
            "tickers": ep["tickers"],
            "n_assets": len(ep["tickers"]),
            "model_multiple": round(float(eq[-1] / eq[0]), 2),
            "equal_weight_multiple": round(float(bench[-1] / bench[0]), 2),
            "vs_equal_weight": round(float(eq[-1] / max(bench[-1], 1e-9)), 3),
            "avg_weight_dispersion": round(dispersion, 4),
            "portfolio_sharpe": round(_annualised_sharpe(sim["port_rets"]), 3),
            "diversifies": bool(dispersion < 0.1),
        }
    return results


# ----------------------------------------------------------------------
# Plots.
# ----------------------------------------------------------------------
def _mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        logger.warning("matplotlib unavailable; skipping plot.")
        return None


def _plot_rebalance(ep, l1, hold_max_w, model_max_w, out_dir) -> None:
    plt = _mpl()
    if plt is None:
        return
    x = ep["timestamps"][: len(model_max_w)]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1.plot(x, l1[: len(x)], color="#d62728")
    ax1.set_ylabel("L1 distance to equal-weight")
    ax1.set_title(
        "Starting at 100% one company → model rebalances to equal-weight"
    )
    ax1.grid(True, alpha=0.3)
    ax2.plot(x, model_max_w * 100, label="Model (rebalanced)", color="#1f77b4")
    ax2.plot(
        x, hold_max_w * 100, label="Buy-and-hold", color="#ff7f0e", ls="--"
    )
    ax2.set_ylabel("Largest single weight (%)")
    ax2.set_title(
        "Concentration over time: model stays balanced, buy-and-hold drifts"
    )
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.savefig(out_dir / "exp_rebalance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_crisis(ts, eq, bench, name, out_dir) -> None:
    plt = _mpl()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ts[: len(eq)], eq / eq[0], label="Model", color="#1f77b4")
    ax.plot(
        ts[: len(bench)],
        bench / bench[0],
        label="Equal-weight",
        color="#ff7f0e",
        ls="--",
    )
    ax.axhline(1.0, color="black", ls=":", alpha=0.4)
    ax.set_title(f"Crisis: {name}")
    ax.set_ylabel("Normalised value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    safe = name.replace(" ", "_").replace("/", "-")
    fig.savefig(
        out_dir / f"exp_crisis_{safe}.png", dpi=160, bbox_inches="tight"
    )
    plt.close(fig)


def _plot_sensitivity(summary, out_dir) -> None:
    plt = _mpl()
    if plt is None:
        return
    items = [
        (k, v["mean_l1_weight_shift"])
        for k, v in summary.items()
        if isinstance(v, dict)
    ]
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(labels, vals, color="#2ca02c")
    ax.set_xlabel("Mean L1 allocation shift (0 = ignores input, 2 = max)")
    ax.set_xlim(0, 2.0)
    ax.set_title(
        "Input-sensitivity: how much the allocation reacts to perturbations"
    )
    ax.grid(True, axis="x", alpha=0.3)
    fig.savefig(out_dir / "exp_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
def _parse_args(argv):
    p = argparse.ArgumentParser(description="Portfolio model behaviour suite.")
    p.add_argument("--experiments", nargs="+", default=list(_ALL), choices=_ALL)
    p.add_argument("--tickers", nargs="+", default=_TRAINED_UNIVERSE)
    p.add_argument("--start", default="1970-01-01")
    p.add_argument("--end", default=None)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/agent/portfolio.pt")
    )
    p.add_argument(
        "--encoded-cache-dir",
        type=Path,
        default=Path("models/cache/encoded_windows"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lifelong/experiments"),
    )
    p.add_argument("--device", default=None)
    p.add_argument("--encoder-device", default=None)
    p.add_argument(
        "--allow-random",
        action="store_true",
        help="Allow an untrained random allocator for smoke tests only.",
    )
    return p.parse_args(argv)


def _parse_date(value):
    return (
        None
        if not value
        else datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    )


def _write_findings(findings: dict, out_dir: Path) -> Path:
    md = ["# Portfolio model — behavioural findings\n"]
    md.append(f"_Generated {datetime.now(UTC).isoformat()}_\n")
    for exp, data in findings.items():
        md.append(f"\n## {exp}\n")
        md.append("```json")
        md.append(json.dumps(data, indent=2))
        md.append("```")
    path = out_dir / "FINDINGS.md"
    path.write_text("\n".join(md))
    return path


def main(argv=None) -> int:
    configure_logging()
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or pick_device()
    encoder_device = args.encoder_device or device
    start, end = _parse_date(args.start), _parse_date(args.end)

    store, encoders = build_real_data_sources(
        device, encoder_device=encoder_device
    )
    findings: dict[str, Any] = {}

    # Shared episode + allocator for the single-universe experiments.
    needs_main = {"rebalance", "crisis", "sensitivity"} & set(args.experiments)
    if needs_main:
        ep = _build_episode(
            store, encoders, args.tickers, start, end, args.encoded_cache_dir
        )
        allocator = PortfolioAllocator(
            checkpoint=args.checkpoint,
            tickers=ep["tickers"],
            device=device,
            allow_random=args.allow_random,
        )
        if "rebalance" in args.experiments:
            logger.info("Experiment: rebalancing signature")
            findings["rebalance"] = _exp_rebalance(
                allocator, ep, args.output_dir
            )
        if "crisis" in args.experiments:
            logger.info("Experiment: crisis stress tests")
            findings["crisis"] = _exp_crisis(allocator, ep, args.output_dir)
        if "sensitivity" in args.experiments:
            logger.info("Experiment: input-sensitivity probe")
            findings["sensitivity"] = _exp_sensitivity(
                allocator, ep, args.output_dir
            )

    if "generalization" in args.experiments:
        logger.info("Experiment: universe generalization")
        universes = {
            "trained (6, cross-sector)": args.tickers,
            "defensive (3)": ["KO", "JNJ", "MCD"],
            "cyclical (3)": ["IBM", "XOM", "GE"],
            "pair (2)": ["KO", "XOM"],
        }
        findings["generalization"] = _exp_generalization(
            args.checkpoint,
            store,
            encoders,
            universes,
            start,
            end,
            args.encoded_cache_dir,
            device,
            args.output_dir,
            args.allow_random,
        )

    (args.output_dir / "findings.json").write_text(
        json.dumps(findings, indent=2)
    )
    md_path = _write_findings(findings, args.output_dir)

    # `print` is allowed in scripts (ruff override).
    print("=" * 66)
    print("  Portfolio model — behavioural simulation suite")
    print("=" * 66)
    for exp in args.experiments:
        print(f"  ✓ {exp}")
    print(f"  Artifacts        : {args.output_dir}")
    print(f"  Findings table   : {md_path}")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
