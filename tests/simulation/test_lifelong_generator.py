# tests/simulation/test_lifelong_generator.py
"""Multi-ticker lifelong generator: a random company's life per episode."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from backend.simulation.generators.scenario_loader import (
    HistoricalEpisodeGenerator,
)


class _FakeStore:
    """Returns a deterministic OHLCV frame per ticker and counts fetches."""

    def __init__(self) -> None:
        self.fetches: list[str] = []

    async def get_historical_window(self, ticker, start, end, freq):
        self.fetches.append(ticker)
        n = 300
        close = np.linspace(10.0, 50.0, n)
        base = datetime(2000, 1, 1)
        time = [base + timedelta(days=i) for i in range(n)]
        return pl.DataFrame(
            {
                "time": time,
                "close": close,
                "open": close,
                "high": close,
                "low": close,
                "volume": np.ones(n),
            }
        )


def _gen(tickers):
    # Non-empty encoders dict with None models keeps real mode but makes the
    # encode return deterministic noise (no actual TFT/Nexus needed).
    return HistoricalEpisodeGenerator(
        timescale_store=_FakeStore(),
        encoders={"tft": None, "nexus": None},
        tickers=tickers,
        lifelong=True,
        rng=np.random.default_rng(0),
    )


def test_lifelong_yields_multiple_distinct_company_lives() -> None:
    g = _gen(["IBM", "XOM", "GE"])
    seen = {next(g)["ticker"] for _ in range(40)}
    assert seen == {"IBM", "XOM", "GE"}  # all companies appear


def test_lifelong_memoises_each_ticker_once() -> None:
    g = _gen(["IBM", "XOM", "GE"])
    for _ in range(40):
        next(g)
    store = g.store
    # Each ticker's life is fetched from the DB at most once (then replayed).
    assert sorted(set(store.fetches)) == ["GE", "IBM", "XOM"]
    assert len(store.fetches) == 3  # exactly one fetch per ticker


def test_single_ticker_lifelong_still_one_life() -> None:
    g = _gen(["IBM"])
    eps = [next(g) for _ in range(5)]
    assert all(e["ticker"] == "IBM" for e in eps)
    assert all(e["synthetic_states"] is True for e in eps)
    assert len(set(id(e) for e in eps)) == 1  # same memoised object replayed
