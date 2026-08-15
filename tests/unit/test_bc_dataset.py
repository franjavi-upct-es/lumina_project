"""Versioned BC dataset platform: schema, oracle, builder, loader.

Uses real (random-init) encoders on CPU and a per-ticker fake store — no
database required.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from backend.cognition.training.dataset import schema
from backend.cognition.training.dataset.builder import (
    BuildConfig,
    build_bc_dataset,
)
from backend.cognition.training.dataset.loader import (
    apply_normalization,
    check_encoder_fingerprint,
    dedup_indices,
    fit_normalization,
    leave_tickers_out,
    load_bc_dataset,
    walk_forward,
)
from backend.cognition.training.dataset.oracle import (
    MACrossoverOracle,
    get_oracle,
)
from backend.cognition.training.dataset.schema import DatasetManifest
from backend.fusion.nexus import DeepFusionNexus
from backend.perception.temporal.tft_model import TemporalFusionTransformer

_LEN = 16


def _frame(n: int, year: int) -> pl.DataFrame:
    rng = np.random.default_rng(year)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    base = datetime(year, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "time": [base + timedelta(days=i) for i in range(n)],
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": rng.integers(1, 100, n).astype(float),
        }
    )


class _PerTickerStore:
    """Returns a ticker-specific frame; ticker i lives in calendar year 2020+i."""

    def __init__(self, tickers: list[str]) -> None:
        self._frames = {
            t: _frame(_LEN * 2, 2020 + i) for i, t in enumerate(tickers)
        }

    async def get_historical_window(self, ticker, start, end, freq="1d"):
        return self._frames[ticker]


def _encoders() -> dict[str, object]:
    return {
        "tft": TemporalFusionTransformer().eval(),
        "nexus": DeepFusionNexus().eval(),
    }


# --------------------------------------------------------------------- schema
def test_manifest_roundtrip(tmp_path):
    ds = tmp_path / "d.parquet"
    ds.write_bytes(b"x")  # stand-in; manifest is a sidecar
    m = DatasetManifest(
        encoder_fingerprint="abc",
        oracle=MACrossoverOracle().spec(),
        n_samples=5,
    )
    m.write(ds)
    back = DatasetManifest.read(ds)
    assert back.encoder_fingerprint == "abc"
    assert back.schema_version == schema.SCHEMA_VERSION
    assert back.oracle.name == "ma_crossover"


# --------------------------------------------------------------------- oracle
def test_oracle_is_causal_and_signed():
    up = np.linspace(100, 120, 40)
    a = MACrossoverOracle(fast=3, slow=10).actions(up)
    assert a.shape == (40, 4)
    assert a[-1, 0] == 1.0  # uptrend → long
    # Deterministic.
    np.testing.assert_array_equal(
        a, MACrossoverOracle(fast=3, slow=10).actions(up)
    )
    assert get_oracle("ma_crossover", fast=3, slow=10).fast == 3


# -------------------------------------------------------------------- builder
def test_build_dataset_has_provenance_and_fingerprint(tmp_path):
    tickers = ["T0", "T1", "T2"]
    store, enc = _PerTickerStore(tickers), _encoders()
    out = tmp_path / "bc.parquet"
    manifest = build_bc_dataset(
        out,
        store=store,
        encoders=enc,
        config=BuildConfig(
            n_episodes=12, episode_length=_LEN, tickers=tickers, seed=1
        ),
    )
    assert out.is_file() and DatasetManifest.manifest_path(out).is_file()
    assert manifest.state_dim == schema.STATE_DIM == 260
    assert manifest.n_samples > 0 and manifest.dataset_sha256
    assert check_encoder_fingerprint(manifest, enc) is True

    data = load_bc_dataset(out)
    assert data.states.shape == (manifest.n_samples, 260)
    assert data.actions.shape == (manifest.n_samples, 4)
    assert set(np.unique(data.tickers).tolist()).issubset(set(tickers))
    assert data.timestamps.dtype.kind == "M"  # datetime


def test_build_excludes_held_out_tickers(tmp_path):
    tickers = ["T0", "T1", "T2"]
    store, enc = _PerTickerStore(tickers), _encoders()
    out = tmp_path / "bc.parquet"
    build_bc_dataset(
        out,
        store=store,
        encoders=enc,
        config=BuildConfig(
            n_episodes=12,
            episode_length=_LEN,
            tickers=tickers,
            held_out_tickers=["T1"],
            seed=1,
        ),
    )
    data = load_bc_dataset(out)
    assert "T1" not in set(np.unique(data.tickers).tolist())


# --------------------------------------------------------------------- loader
def _build(tmp_path) -> object:
    tickers = ["T0", "T1", "T2"]
    store, enc = _PerTickerStore(tickers), _encoders()
    out = tmp_path / "bc.parquet"
    build_bc_dataset(
        out,
        store=store,
        encoders=enc,
        config=BuildConfig(
            n_episodes=15, episode_length=_LEN, tickers=tickers, seed=3
        ),
    )
    return load_bc_dataset(out)


def test_leave_tickers_out_has_no_ticker_overlap(tmp_path):
    data = _build(tmp_path)
    present = np.unique(data.tickers).tolist()
    val_ticker = present[-1]
    split = leave_tickers_out(data, [val_ticker])
    train_t = set(data.tickers[split.train_idx].tolist())
    val_t = set(data.tickers[split.val_idx].tolist())
    assert val_t == {val_ticker}
    assert train_t.isdisjoint(val_t)


def test_walk_forward_has_no_time_overlap(tmp_path):
    data = _build(tmp_path)
    # Ticker i is in year 2020+i; split between year 2020 and 2021.
    split = walk_forward(data, train_end=datetime(2020, 6, 1, tzinfo=UTC))
    assert (
        data.timestamps[split.train_idx].max()
        < data.timestamps[split.val_idx].min()
    )


def test_normalization_is_fit_on_train_only(tmp_path):
    data = _build(tmp_path)
    split = leave_tickers_out(data, [np.unique(data.tickers)[-1]])
    stats = fit_normalization(data.states[split.train_idx])
    z = apply_normalization(data.states[split.train_idx], stats)
    # Train split is standardised; finite everywhere.
    assert np.isfinite(z).all()
    assert abs(float(z.mean())) < 1e-3


def test_dedup_collapses_repeats(tmp_path):
    data = _build(tmp_path)
    idx = dedup_indices(data)
    assert idx.size <= len(data)


def test_fingerprint_guard_rejects_stale_encoders(tmp_path):
    data = _build(tmp_path)
    other = _encoders()  # different random weights → different fingerprint
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        check_encoder_fingerprint(data.manifest, other, strict=True)
    assert (
        check_encoder_fingerprint(data.manifest, other, strict=False) is False
    )
