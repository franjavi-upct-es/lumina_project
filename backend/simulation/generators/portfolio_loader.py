# backend/simulation/generators/portfolio_loader.py
"""Aligned multi-asset episode generator for the portfolio env.

Builds one continuous *lifelong* episode per ticker (reusing the single-ticker
:class:`HistoricalEpisodeGenerator` — same DB fetch, encoders and cache), then
aligns them on the intersection of their trading-day timestamps so every asset
shares a common time axis. The result is a portfolio episode of shape ``(N, T)``
prices / ``(N, T, 256)`` market_states consumed by
:class:`~backend.simulation.environments.portfolio_env.PortfolioTradingEnv`.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from backend.data_engine.storage.timescale import Frequency
from backend.simulation.generators.scenario_loader import (
    HistoricalEpisodeGenerator,
)


class PortfolioEpisodeGenerator:
    """Yield a single aligned multi-asset lifelong episode (memoised)."""

    def __init__(
        self,
        timescale_store: Any,
        encoders: dict[str, Any],
        tickers: list[str],
        start: datetime | None = None,
        end: datetime | None = None,
        freq: Frequency = "1d",
        cache_dir: Path | str | None = None,
        per_timestep_encoding: bool = True,
        encode_batch_size: int = 256,
        allow_synthetic_fallback: bool = False,
    ) -> None:
        if len(tickers) < 2:
            raise ValueError(
                "PortfolioEpisodeGenerator needs at least 2 tickers; got "
                f"{tickers}."
            )
        self.tickers = list(tickers)
        self._subs = [
            HistoricalEpisodeGenerator(
                timescale_store=timescale_store,
                encoders=encoders,
                start=start,
                end=end,
                freq=freq,
                tickers=[t],
                lifelong=True,
                cache_dir=cache_dir,
                per_timestep_encoding=per_timestep_encoding,
                encode_batch_size=encode_batch_size,
                allow_synthetic_fallback=allow_synthetic_fallback,
            )
            for t in tickers
        ]
        self._episode: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._episode is None:
            self._episode = self._build()
        return self._episode

    # ------------------------------------------------------------------
    def _build(self) -> dict[str, Any]:
        per = [next(iter(g)) for g in self._subs]

        # Common trading days across all assets (handles different listing
        # dates / holidays). Each asset's series is sorted ascending.
        common = np.asarray(per[0]["timestamps"])
        for ep in per[1:]:
            common = np.intersect1d(common, np.asarray(ep["timestamps"]))
        if common.size < 2:
            raise ValueError(
                "No overlapping dates across portfolio tickers "
                f"{self.tickers}; backfill them over a common range."
            )

        prices, states, vols = [], [], []
        for ep in per:
            ts = np.asarray(ep["timestamps"])
            idx = np.searchsorted(ts, common)  # common ⊆ ts, both sorted
            prices.append(np.asarray(ep["prices"])[idx])
            states.append(np.asarray(ep["market_states"])[idx])
            vol = ep.get("volatility")
            vols.append(
                np.asarray(vol)[idx]
                if vol is not None
                else np.full(common.size, 0.01, dtype=np.float32)
            )

        logger.info(
            "Portfolio episode: {} assets {} aligned to {} common bars.",
            len(self.tickers),
            self.tickers,
            common.size,
        )
        return {
            "tickers": list(self.tickers),
            "prices": np.stack(prices).astype(np.float32),
            "market_states": np.stack(states).astype(np.float32),
            "volatility": np.stack(vols).astype(np.float32),
            "timestamps": common,
            "synthetic_states": any(
                ep.get("synthetic_states", False) for ep in per
            ),
        }
