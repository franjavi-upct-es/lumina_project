# backend/cognition/training/dataset/builder.py
"""Build a versioned BC dataset from real-mode historical episodes.

This is the *only* sanctioned way to produce BC training data. It samples
per-ticker episodes through :class:`HistoricalEpisodeGenerator` (so the states
are the agent's exact 256-d ``market_state`` + 4 portfolio channels), labels
each step with a deterministic oracle, attaches provenance (ticker, timestamp,
volatility regime), and writes a Parquet + manifest pair.

The encoder fingerprint of the live encoders is stamped into the manifest, so a
dataset can never be silently paired with a different encoder than the one that
produced its states.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from loguru import logger

from backend.cognition.training.dataset import schema
from backend.cognition.training.dataset.oracle import get_oracle
from backend.cognition.training.dataset.schema import (
    DatasetManifest,
    sha256_file,
)
from backend.config.constants import ACTION_DIM
from backend.simulation.generators.scenario_loader import (
    HistoricalEpisodeGenerator,
    _encoder_fingerprint,
    _run_db,
)

# Daily |log-return| thresholds for the coarse volatility regime label.
_REGIME_THRESHOLDS: tuple[float, float] = (
    0.01,
    0.02,
)  # → {0: calm, 1: normal, 2: stressed}


@dataclass
class BuildConfig:
    """Knobs for a dataset build."""

    n_episodes: int = 200
    oracle_name: str = "ma_crossover"
    oracle_params: dict[str, float] = field(default_factory=dict)
    freq: str = "1d"
    episode_length: int = 240
    per_timestep_encoding: bool = False
    seed: int = 7
    tickers: list[str] | None = None
    """Explicit universe, or ``None`` to discover every ticker in ohlcv_1m."""
    held_out_tickers: list[str] = field(default_factory=list)
    """Tickers to *exclude* from this dataset (reserved for unseen-ticker tests)."""


def _vol_regime(volatility: np.ndarray) -> np.ndarray:
    """Map per-bar |log-return| volatility to a coarse regime id in {0,1,2}."""
    return np.digitize(volatility, _REGIME_THRESHOLDS).astype(np.int8)


def _resolve_tickers(store: Any, config: BuildConfig) -> list[str]:
    """Resolve the training ticker universe, excluding held-out tickers."""
    universe = config.tickers
    if universe is None:
        try:
            universe = _run_db(store.list_tickers())
        except Exception as exc:  # pragma: no cover - DB env error
            raise RuntimeError(
                f"Could not discover tickers from the store: {exc}"
            ) from exc
    held = set(config.held_out_tickers)
    train_tickers = [t for t in universe if t not in held]
    if not train_tickers:
        raise ValueError(
            f"No tickers left to build from after excluding {sorted(held)} "
            f"from universe {universe}."
        )
    return train_tickers


def build_bc_dataset(
    output_path: Path | str,
    *,
    store: Any,
    encoders: dict[str, Any],
    config: BuildConfig | None = None,
    cache_dir: Path | str | None = None,
) -> DatasetManifest:
    """Build a BC dataset and write ``<output_path>`` (+ manifest sidecar).

    Returns the written :class:`DatasetManifest`. Raises if every sampled
    episode fell back to synthetic (which means the store/encoders are not
    actually producing real data).
    """
    config = config or BuildConfig()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tickers = _resolve_tickers(store, config)
    oracle = get_oracle(config.oracle_name, **config.oracle_params)
    gen = HistoricalEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        episode_length=config.episode_length,
        freq=config.freq,  # type: ignore[arg-type]
        tickers=tickers,
        rng=np.random.default_rng(config.seed),
        cache_dir=cache_dir,
        per_timestep_encoding=config.per_timestep_encoding,
        allow_synthetic_fallback=False,
    )

    states_all: list[np.ndarray] = []
    actions_all: list[np.ndarray] = []
    tickers_all: list[str] = []
    timestamps_all: list[np.datetime64] = []
    regimes_all: list[int] = []
    episode_ids: list[int] = []
    steps_all: list[int] = []
    n_synthetic = 0

    for ep_idx in range(config.n_episodes):
        ep = next(iter(gen))
        if ep.get("synthetic", False):
            n_synthetic += 1
            continue
        prices = np.asarray(ep["prices"], dtype=np.float32)
        market_states = np.asarray(
            ep["market_states"], dtype=np.float32
        )  # (T, 256)
        t = market_states.shape[0]
        # Agent serving contract: market_state + 4 zeroed portfolio channels.
        states = np.concatenate(
            [market_states, np.zeros((t, schema.PORTFOLIO_DIM), np.float32)], 1
        )
        actions = oracle.actions(prices).astype(np.float32)  # (T, ACTION_DIM)
        regimes = _vol_regime(np.asarray(ep["volatility"], dtype=np.float32))
        ts = np.asarray(ep["timestamps"]).astype("datetime64[s]")

        states_all.append(states)
        actions_all.append(actions)
        tickers_all.extend([ep["ticker"]] * t)
        timestamps_all.extend(ts.tolist())
        regimes_all.extend(regimes.tolist())
        episode_ids.extend([ep_idx] * t)
        steps_all.extend(range(t))

    if not states_all:
        raise RuntimeError(
            f"All {config.n_episodes} sampled episodes fell back to synthetic; the "
            "store/encoders are not producing real data. Check TimescaleDB is "
            "populated and encoders are loaded."
        )
    if n_synthetic:
        logger.warning(
            "Skipped {} synthetic-fallback episode(s) during build.",
            n_synthetic,
        )

    states_arr = np.concatenate(states_all, axis=0).astype(np.float32)
    actions_arr = np.concatenate(actions_all, axis=0).astype(np.float32)
    n = states_arr.shape[0]

    df = pl.DataFrame(
        {
            schema.COL_STATE: pl.Series(
                schema.COL_STATE,
                list(states_arr),
                dtype=pl.Array(pl.Float32, schema.STATE_DIM),
            ),
            schema.COL_ACTION: pl.Series(
                schema.COL_ACTION,
                list(actions_arr),
                dtype=pl.Array(pl.Float32, ACTION_DIM),
            ),
            schema.COL_WEIGHT: pl.Series(
                schema.COL_WEIGHT, np.ones(n, np.float32)
            ),
            schema.COL_TICKER: pl.Series(
                schema.COL_TICKER, tickers_all, dtype=pl.Utf8
            ),
            schema.COL_TIMESTAMP: pl.Series(
                schema.COL_TIMESTAMP, timestamps_all
            ).cast(pl.Datetime("us")),
            schema.COL_REGIME: pl.Series(
                schema.COL_REGIME, regimes_all, dtype=pl.Int8
            ),
            schema.COL_EPISODE: pl.Series(
                schema.COL_EPISODE, episode_ids, dtype=pl.Int32
            ),
            schema.COL_STEP: pl.Series(
                schema.COL_STEP, steps_all, dtype=pl.Int32
            ),
        }
    )
    df.write_parquet(output_path)

    manifest = DatasetManifest(
        encoder_fingerprint=_encoder_fingerprint(encoders),
        source="real_episode",
        freq=config.freq,
        episode_length=config.episode_length,
        oracle=oracle.spec(),
        tickers=sorted(set(tickers_all)),
        n_samples=n,
        seed=config.seed,
        per_timestep_encoding=config.per_timestep_encoding,
        dataset_sha256=sha256_file(output_path),
    )
    manifest.write(output_path)
    logger.success(
        "Built BC dataset: {} samples from {} ticker(s) → {}",
        n,
        len(manifest.tickers),
        output_path,
    )
    return manifest
