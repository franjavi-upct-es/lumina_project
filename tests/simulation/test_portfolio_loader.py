# tests/simulation/test_portfolio_loader.py
"""PortfolioEpisodeGenerator aligns multiple assets on common trading days."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from backend.config.constants import NEXUS_OUTPUT_DIM
from backend.simulation.generators.portfolio_loader import (
    PortfolioEpisodeGenerator,
)

# Different listing dates per ticker -> the aligned episode is their overlap.
_OFFSETS = {"A": 0, "B": 31, "C": 10}
_N = 300


class _FakeStore:
    async def get_historical_window(self, ticker, start, end, freq):
        base = datetime(2000, 1, 1) + timedelta(days=_OFFSETS[ticker])
        time = [base + timedelta(days=i) for i in range(_N)]
        close = np.linspace(10.0, 50.0, _N)
        return pl.DataFrame(
            {
                "time": time,
                "close": close,
                "open": close,
                "high": close,
                "low": close,
                "volume": np.ones(_N),
            }
        )


def _gen(tickers):
    return PortfolioEpisodeGenerator(
        timescale_store=_FakeStore(),
        encoders={"tft": None, "nexus": None},
        tickers=tickers,
        per_timestep_encoding=False,
        allow_synthetic_fallback=True,
    )


def test_aligns_assets_to_common_trading_days() -> None:
    ep = next(iter(_gen(["A", "B", "C"])))
    # A:[0,299] B:[31,330] C:[10,309] -> common days 31..299 = 269 bars.
    assert ep["prices"].shape == (3, 269)
    assert ep["market_states"].shape == (3, 269, NEXUS_OUTPUT_DIM)
    assert ep["tickers"] == ["A", "B", "C"]
    assert ep["synthetic_states"] is True
    ts = ep["timestamps"]
    assert (np.diff(ts.astype("datetime64[s]")).astype(np.int64) > 0).all()


def test_requires_at_least_two_tickers() -> None:
    with pytest.raises(ValueError, match="at least 2 tickers"):
        _gen(["A"])
