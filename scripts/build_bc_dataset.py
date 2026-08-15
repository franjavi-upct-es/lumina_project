# scripts/build_bc_dataset.py
"""CLI: build a versioned, provenance-rich BC dataset from real episodes.

This replaces the old ``merge_bc_datasets`` flow. It loads the frozen encoders +
TimescaleDB, samples per-ticker historical episodes, labels them with a
deterministic oracle, and writes a Parquet + manifest pair whose fingerprint
ties it to the encoders that produced the states.

Usage
-----
    uv run python -m scripts.build_bc_dataset \
        --output artifacts/bc/dataset_v1.parquet \
        --n-episodes 400 --oracle ma_crossover \
        --held-out-tickers AAPL MSFT

Exit codes
----------
0 — dataset written
1 — environment error (no data / encoders / DB)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

from backend.cognition.agent.runtime import pick_device
from backend.cognition.training.dataset.builder import (
    BuildConfig,
    build_bc_dataset,
)
from backend.cognition.training.encoder_bundle import build_real_data_sources
from backend.config.logging import configure_logging


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a versioned BC dataset.")
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/bc/dataset.parquet")
    )
    p.add_argument("--n-episodes", type=int, default=400)
    p.add_argument("--oracle", default="ma_crossover")
    p.add_argument("--episode-length", type=int, default=240)
    p.add_argument("--freq", choices=["1m", "5m", "1h", "1d"], default="1d")
    p.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Universe; default = all in DB.",
    )
    p.add_argument(
        "--held-out-tickers",
        nargs="+",
        default=[],
        help="Exclude these tickers.",
    )
    p.add_argument("--per-timestep-encoding", action="store_true")
    p.add_argument(
        "--cache-dir", type=Path, default=Path("models/cache/encoded_windows")
    )
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_args(argv)
    device = args.device or pick_device()

    try:
        logger.info("Loading encoder bundle + Timescale store on {}...", device)
        store, encoders = build_real_data_sources(device)
        manifest = build_bc_dataset(
            args.output,
            store=store,
            encoders=encoders,
            config=BuildConfig(
                n_episodes=args.n_episodes,
                oracle_name=args.oracle,
                freq=args.freq,
                episode_length=args.episode_length,
                per_timestep_encoding=args.per_timestep_encoding,
                seed=args.seed,
                tickers=args.tickers,
                held_out_tickers=args.held_out_tickers,
            ),
            cache_dir=args.cache_dir,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("Dataset build failed: {}", exc)
        return 1

    logger.success(
        "Wrote {} samples ({} tickers) → {}",
        manifest.n_samples,
        len(manifest.tickers),
        args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
