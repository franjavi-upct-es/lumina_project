# scripts/infer_portfolio.py
"""One-shot portfolio inference: today's target allocation for the universe.

Loads the trained allocator (``models/agent/portfolio.pt`` + its manifest), fetches
the latest aligned market data for the universe, encodes the most recent bar to a
per-asset ``market_state``, and prints the deterministic **target weights** the
model wants to hold right now — plus the rebalancing trades from your current
holdings, if you pass them.

Usage
-----
    uv run python scripts/infer_portfolio.py
    uv run python scripts/infer_portfolio.py --current-weights 0.2 0.2 0.2 0.1 0.1 0.2

Universe and decode settings come from the checkpoint manifest (no train/serve
skew). Requires a populated TimescaleDB and frozen encoders.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from loguru import logger

from backend.cognition.agent.portfolio_inference import PortfolioAllocator
from backend.cognition.agent.runtime import pick_device
from backend.cognition.training.encoder_bundle import build_real_data_sources
from backend.config.logging import configure_logging
from backend.simulation.generators.portfolio_loader import (
    PortfolioEpisodeGenerator,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Print today's target portfolio allocation."
    )
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/agent/portfolio.pt")
    )
    p.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Override the universe (default: from the checkpoint manifest).",
    )
    p.add_argument(
        "--start", default="1970-01-01", help="History window start."
    )
    p.add_argument("--end", default=None, help="As-of date (default: latest).")
    p.add_argument(
        "--current-weights",
        nargs="+",
        type=float,
        default=None,
        help="Current holdings (aligned to the universe) for trade sizing.",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--encoder-device", default=None)
    p.add_argument(
        "--allow-random",
        action="store_true",
        help="Allow an untrained random allocator for a smoke test only.",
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


def _universe(args: argparse.Namespace) -> list[str]:
    if args.tickers:
        return list(args.tickers)
    manifest = args.checkpoint.with_suffix(".manifest.json")
    if manifest.is_file():
        tickers = json.loads(manifest.read_text()).get("tickers")
        if tickers:
            return list(tickers)
    raise SystemExit(
        "No --tickers given and no usable manifest next to the checkpoint."
    )


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    device = args.device or pick_device()
    encoder_device = args.encoder_device or device
    tickers = _universe(args)

    logger.info("Inference universe: {}", tickers)
    store, encoders = build_real_data_sources(
        device, encoder_device=encoder_device
    )
    gen = PortfolioEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        tickers=tickers,
        start=_parse_date(args.start),
        end=_parse_date(args.end),
        cache_dir=args.encoded_cache_dir,
        per_timestep_encoding=True,
    )
    episode = next(iter(gen))
    # The most recent aligned bar is "now".
    market_states = np.asarray(episode["market_states"])[:, -1, :]  # (N, 256)
    as_of = np.asarray(episode["timestamps"])[-1]

    allocator = PortfolioAllocator(
        checkpoint=args.checkpoint,
        tickers=list(episode["tickers"]),
        device=device,
        allow_random=args.allow_random,
    )
    current = (
        np.asarray(args.current_weights, dtype=np.float64)
        if args.current_weights is not None
        else None
    )
    if current is not None and current.size != len(tickers):
        raise SystemExit(
            f"--current-weights needs {len(tickers)} values, got {current.size}."
        )
    result = allocator.allocate(market_states, current_weights=current)

    # `print` is allowed in scripts (ruff override).
    print("=" * 60)
    print(f"  Target allocation as of {str(as_of)[:10]}")
    print("=" * 60)
    for t, w in sorted(
        result["weights"].items(), key=lambda kv: kv[1], reverse=True
    ):
        bar = "█" * round(w * 40)
        print(f"    {t:<6} {w * 100:5.1f}%  {bar}")
    if result["cash_weight"] > 1e-3:
        print(f"    {'cash':<6} {result['cash_weight'] * 100:5.1f}%")
    if current is not None:
        print("-" * 60)
        print("  Rebalancing trades (Δ weight):")
        for t, d in result["trades"].items():
            if abs(d) > 1e-4:
                side = "BUY " if d > 0 else "SELL"
                print(f"    {side} {t:<6} {d * 100:+5.1f}%")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
