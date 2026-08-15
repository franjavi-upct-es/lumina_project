"""Encoded-window cache for the historical episode generator.

The cache memoizes the fused ``market_state`` a window maps to, so repeated
episodes skip the TFT+Nexus forward pass. These tests use real (randomly
initialised) encoders on CPU and a fake store — no database required.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from backend.fusion.nexus import DeepFusionNexus
from backend.perception.temporal.tft_model import TemporalFusionTransformer
from backend.simulation.generators.scenario_loader import (
    HistoricalEpisodeGenerator,
    _encoder_fingerprint,
)

_LENGTH = 16


def _fake_frame(n: int) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    close = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
    return pl.DataFrame(
        {
            "time": [
                datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i)
                for i in range(n)
            ],
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": rng.integers(1, 100, n).astype(np.float64),
        }
    )


class _FakeStore:
    """Returns the same frame for every window, so two samples collide on the
    content-addressed cache key (deterministic cache hits)."""

    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    async def get_historical_window(self, ticker, start, end, freq="1d"):
        return self._frame


def _encoders() -> dict[str, object]:
    return {
        "tft": TemporalFusionTransformer().eval(),
        "nexus": DeepFusionNexus().eval(),
    }


def _make_gen(
    cache_dir, encoders, per_timestep=False
) -> HistoricalEpisodeGenerator:
    return HistoricalEpisodeGenerator(
        timescale_store=_FakeStore(_fake_frame(_LENGTH * 2)),
        encoders=encoders,
        episode_length=_LENGTH,
        freq="1d",
        tickers=["TEST"],  # explicit → no list_tickers() discovery call
        cache_dir=cache_dir,
        per_timestep_encoding=per_timestep,
        encode_window_bars=8,
    )


def test_cache_writes_then_hits(tmp_path):
    gen = _make_gen(tmp_path, _encoders())
    first = next(iter(gen))
    assert first["synthetic"] is False
    assert gen._cache_misses == 1 and gen._cache_hits == 0
    # A file was persisted under an encoder-fingerprint subdir.
    cached = list(tmp_path.rglob("*.npy"))
    assert len(cached) == 1

    second = next(iter(gen))
    assert gen._cache_hits == 1  # identical window content -> cache hit
    np.testing.assert_array_equal(
        first["market_states"], second["market_states"]
    )


def test_cache_is_correct_matches_uncached(tmp_path):
    """A cached run must produce the same market_state as an uncached run."""
    encoders = _encoders()  # shared so both paths use identical weights
    cached_states = next(iter(_make_gen(tmp_path, encoders)))["market_states"]
    uncached_states = next(iter(_make_gen(None, encoders)))["market_states"]
    np.testing.assert_allclose(
        cached_states, uncached_states, rtol=1e-5, atol=1e-6
    )


def test_fingerprint_namespaces_the_cache(tmp_path):
    """Different encoder weights must not collide in the cache directory."""
    gen_a = _make_gen(tmp_path, _encoders())
    gen_b = _make_gen(tmp_path, _encoders())
    assert gen_a._cache_dir is not None and gen_b._cache_dir is not None
    assert gen_a._cache_dir != gen_b._cache_dir  # distinct fingerprints
    assert gen_a._cache_dir.name == _encoder_fingerprint(gen_a.encoders)


def test_per_timestep_encoding_varies_within_episode(tmp_path):
    """Per-timestep encoding must produce a time-varying state, unlike the
    tiled path where every row is identical."""
    encoders = _encoders()
    tiled = next(iter(_make_gen(tmp_path / "tile", encoders)))["market_states"]
    seq = next(iter(_make_gen(tmp_path / "seq", encoders, per_timestep=True)))[
        "market_states"
    ]

    assert tiled.shape == seq.shape == (_LENGTH, tiled.shape[1])
    # Tiled: all rows identical. Per-timestep: rows differ across the episode.
    assert np.allclose(tiled - tiled[0], 0.0)
    assert not np.allclose(seq - seq[0], 0.0)


def test_per_timestep_cache_roundtrips_and_does_not_collide(tmp_path):
    """The per-timestep sequence is cached (n, D) and keyed apart from the
    tiled entry, so both can coexist for the same window."""
    encoders = _encoders()
    gen = _make_gen(tmp_path, encoders, per_timestep=True)
    first = next(iter(gen))["market_states"]
    assert gen._cache_misses == 1 and gen._cache_hits == 0
    second = next(iter(gen))["market_states"]
    assert gen._cache_hits == 1
    np.testing.assert_array_equal(first, second)

    # A tiled generator over the same window must not collide with the seq entry.
    tiled_gen = _make_gen(tmp_path, encoders, per_timestep=False)
    next(iter(tiled_gen))
    assert tiled_gen._cache_misses == 1  # distinct tag → its own (miss) entry


def test_real_mode_can_disable_synthetic_fallback() -> None:
    store = _FakeStore(_fake_frame(_LENGTH * 2))
    with pytest.raises(
        ValueError,
        match="Synthetic fallback is disabled",
    ):
        HistoricalEpisodeGenerator(
            timescale_store=store,
            encoders={},
            tickers=["TEST"],
            allow_synthetic_fallback=False,
        )


def test_held_out_tickers_excluded_from_universe():
    enc = _encoders()
    gen = HistoricalEpisodeGenerator(
        timescale_store=_FakeStore(_fake_frame(_LENGTH * 2)),
        encoders=enc,
        episode_length=_LENGTH,
        freq="1d",
        tickers=["A", "B", "C"],
        held_out_tickers=["B"],
    )
    assert "B" not in gen.tickers
    assert set(gen.tickers) == {"A", "C"}

    with pytest.raises(ValueError, match="removed every ticker"):
        HistoricalEpisodeGenerator(
            timescale_store=_FakeStore(_fake_frame(_LENGTH * 2)),
            encoders=enc,
            episode_length=_LENGTH,
            tickers=["A"],
            held_out_tickers=["A"],
        )


def test_corrupt_cache_entry_recomputes(tmp_path):
    gen = _make_gen(tmp_path, _encoders())
    first = next(iter(gen))
    cached = next(iter(tmp_path.rglob("*.npy")))
    cached.write_bytes(b"not a valid npy file")

    recovered = next(iter(gen))  # should warn + recompute, not crash
    np.testing.assert_array_equal(
        first["market_states"], recovered["market_states"]
    )
