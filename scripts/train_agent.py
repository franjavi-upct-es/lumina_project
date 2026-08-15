# scripts/train_agent.py
"""CLI: run the full Spartan curriculum end-to-end.

Thin wrapper around :func:`backend.cognition.training.trainer.train_full_curriculum`.
Exists so the Docker ``brain`` image can launch training via
``LUMINA_SERVICE_MODE=train_agent`` without the entrypoint needing to
know any Python-level details.

Exit codes
----------
0 — curriculum completed; the final checkpoint is at
    ``models/agent/final.pt`` and ``models/agent/manifest.json``
    records the run metadata.
1 — a curriculum phase failed its acceptance gate.
2 — environment error (e.g. missing checkpoint, missing config).

Usage
-----
    python -m scripts.train_agent
    python -m scripts.train_agent --episodes-dr 200 --episodes-sharpe 500
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from backend.cognition.training.trainer import train_full_curriculum
from backend.config.logging import configure_logging


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full Spartan curriculum (BC → DR → Sharpe).",
    )
    parser.add_argument(
        "--bc-epochs",
        type=int,
        default=20,
        help="Number of epochs for the Behavioural Cloning warm-start.",
    )
    parser.add_argument(
        "--bc-dataset",
        type=Path,
        help="Path to a feedback .npz dataset for Behavioral Cloning.",
    )
    parser.add_argument(
        "--episodes-dr",
        type=int,
        default=500,
        help="Number of episodes for the Domain-Randomisation phase.",
    )
    parser.add_argument(
        "--episodes-sharpe",
        type=int,
        default=1000,
        help="Number of episodes for the Sharpe-optimisation phase.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Force device ('cuda' or 'cpu'). Defaults to auto-detect.",
    )
    parser.add_argument(
        "--use-historical",
        action="store_true",
        help=(
            "Train on real market states via TimescaleDB + frozen encoders "
            "instead of synthetic episodes. Requires encoder checkpoints "
            "(or ALLOW_RANDOM_MODELS) and a reachable TimescaleDB."
        ),
    )
    parser.add_argument(
        "--cache-encoded-windows",
        action="store_true",
        help=(
            "Memoize encoded market_state windows to disk so repeated "
            "episodes/epochs skip the TFT+Nexus forward pass. Only affects "
            "--use-historical runs."
        ),
    )
    parser.add_argument(
        "--encoded-cache-dir",
        type=Path,
        default=Path("models/cache/encoded_windows"),
        help="Directory for the encoded-window cache (with --cache-encoded-windows).",
    )
    parser.add_argument(
        "--per-timestep-encoding",
        action="store_true",
        help=(
            "Emit a distinct market_state per bar from a rolling lookback, "
            "instead of one encoding tiled across the episode. Gives the agent "
            "an intra-episode signal. Only affects --use-historical runs; pair "
            "with --cache-encoded-windows to amortise the extra encode cost."
        ),
    )
    parser.add_argument(
        "--lifelong",
        action="store_true",
        help=(
            "Lifelong mode: train on ONE continuous single-ticker life over "
            "[--start, --end] starting from --initial-capital (e.g. $100 in the "
            "1970s), with a --observation-lag-steps data-appearance delay and no "
            "mid-life drawdown termination. Implies --use-historical and "
            "per-timestep encoding; requires --ticker."
        ),
    )
    parser.add_argument(
        "--ticker",
        default=None,
        help="Primary ticker for --lifelong (e.g. IBM). Must exist in TimescaleDB.",
    )
    parser.add_argument(
        "--lifelong-tickers",
        nargs="+",
        default=None,
        help=(
            "Universe of tickers for --lifelong training: each episode is a "
            "random company's full life, so the agent learns the general skill "
            "of growing a stake over decades instead of memorising one path. "
            "Defaults to just --ticker (single life). Narrate (run_lifelong_sim) "
            "on a ticker NOT in this set for a true out-of-sample test."
        ),
    )
    parser.add_argument(
        "--start",
        default=None,
        help="Lifelong start date, YYYY-MM-DD (e.g. 1970-01-01).",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Lifelong end date, YYYY-MM-DD. Defaults to the generator's default.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=100_000.0,
        help="Starting equity for the trading env. Lifelong story uses 100.",
    )
    parser.add_argument(
        "--observation-lag-steps",
        type=int,
        default=0,
        help=(
            "Data-appearance delay in bars: the agent perceives the market_state "
            "from N bars ago while PnL settles on the true price (the 'doubt' "
            "handicap). 0 disables it."
        ),
    )
    parser.add_argument(
        "--encoder-device",
        default=None,
        help=(
            "Device for the frozen TFT+Nexus encoders, e.g. 'cpu' to keep them "
            "off the GPU and free VRAM for the agent (the encode then overlaps "
            "with GPU training via --prefetch-episodes). Defaults to the agent "
            "device."
        ),
    )
    parser.add_argument(
        "--prefetch-episodes",
        type=int,
        default=0,
        help=(
            "Background episode prefetch buffer. >0 generates+encodes episodes "
            "on a worker thread so the GPU does not idle waiting for the next "
            "episode (pairs with --encoder-device cpu). 0 disables it. Only "
            "affects the historical/lifelong path; 2 is a good starting value."
        ),
    )
    parser.add_argument(
        "--turnover-penalty",
        type=float,
        default=0.0,
        help=(
            "Anti-churn penalty, as a MULTIPLE of the realistic per-trade cost "
            "(slippage+commission) in reward units — length-robust, so the same "
            "value is safe on a 240-step window and a 14k-step lifelong episode. "
            "0 (default) = off; 1 ≈ one extra trade-cost; 5-20 = strong. Too high "
            "makes the agent go inert."
        ),
    )
    parser.add_argument(
        "--benchmark-relative",
        action="store_true",
        help=(
            "Reward EXCESS return over buy-and-hold instead of raw PnL, so the "
            "agent must beat just-holding to score positive (matching the market "
            "scores ~0). Makes the acceptance gate certify real alpha rather than "
            "bull-market drift. Recommended for the lifelong goal."
        ),
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=0,
        help=(
            "Parallel environments for the DR + Sharpe phases. >1 batches the "
            "agent forward pass across N envs to raise GPU utilisation "
            "(vectorized rollouts). 0 (default) = auto: 8 on CUDA, 1 on CPU, so "
            "the GPU path is used by default and never silently skipped. Pass 1 "
            "to force the single-env loop."
        ),
    )
    return parser.parse_args(argv)


def _parse_date(value: str | None) -> datetime | None:
    """Parse a YYYY-MM-DD CLI date into a UTC datetime, or None."""
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)

    if args.lifelong:
        if not args.ticker:
            logger.error("--lifelong requires --ticker (e.g. --ticker IBM).")
            return 2
        # Lifelong is inherently a real-data, single-ticker run.
        args.use_historical = True

    # Resolve the agent device once (a robust CUDA probe, so a card whose kernel
    # set is missing falls back to CPU instead of crashing), and use it to
    # auto-pick num_envs: vectorized rollouts on GPU, single-env on CPU. This is
    # what stops the vectorized path being silently skipped when NUM_ENVS/
    # --num-envs is left unset.
    from backend.cognition.agent.runtime import pick_device

    device = args.device or pick_device()
    num_envs = (
        args.num_envs if args.num_envs > 0 else (8 if device == "cuda" else 1)
    )
    logger.info(
        "Agent device={}; num_envs={} ({}).",
        device,
        num_envs,
        "auto" if args.num_envs <= 0 else "explicit",
    )

    timescale_store = None
    encoders = None
    if args.use_historical:
        from backend.cognition.training.encoder_bundle import (
            build_real_data_sources,
        )

        encoder_device = args.encoder_device or device
        logger.info(
            "Real-mode training: loading encoder bundle (device={}) + "
            "Timescale store (agent device={})...",
            encoder_device,
            device,
        )
        timescale_store, encoders = build_real_data_sources(
            device, encoder_device=encoder_device
        )

    encoded_cache_dir = (
        args.encoded_cache_dir if args.cache_encoded_windows else None
    )

    try:
        final_path = train_full_curriculum(
            bc_epochs=args.bc_epochs,
            bc_dataset_path=args.bc_dataset,
            episodes_dr=args.episodes_dr,
            episodes_sharpe=args.episodes_sharpe,
            device=device,
            use_historical_bc=args.use_historical,
            timescale_store=timescale_store,
            encoders=encoders,
            encoded_cache_dir=encoded_cache_dir,
            per_timestep_encoding=args.per_timestep_encoding,
            lifelong=args.lifelong,
            initial_capital=args.initial_capital,
            observation_lag_steps=args.observation_lag_steps,
            start=_parse_date(args.start),
            end=_parse_date(args.end),
            ticker=args.ticker,
            lifelong_tickers=args.lifelong_tickers,
            prefetch_buffer=args.prefetch_episodes,
            num_envs=num_envs,
            turnover_penalty_coef=args.turnover_penalty,
            benchmark_relative_reward=args.benchmark_relative,
        )
    except RuntimeError as exc:
        # A curriculum phase failed its gate; this is the documented
        # exit path for "the agent did not learn well enough yet".
        logger.error(f"Curriculum failed: {exc}")
        return 1
    except FileNotFoundError as exc:
        logger.error(f"Missing prerequisite: {exc}")
        return 2
    logger.success(f"Curriculum complete. Final model at {final_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
