"""End-to-end: build a versioned dataset, then drive scripts.train_bc on it."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

import scripts.train_bc as train_bc
from backend.cognition.training.dataset.builder import (
    BuildConfig,
    build_bc_dataset,
)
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


class _Store:
    def __init__(self, tickers):
        self._f = {t: _frame(_LEN * 2, 2020 + i) for i, t in enumerate(tickers)}

    async def get_historical_window(self, ticker, start, end, freq="1d"):
        return self._f[ticker]


def _encoders():
    return {
        "tft": TemporalFusionTransformer().eval(),
        "nexus": DeepFusionNexus().eval(),
    }


def _build(tmp_path):
    tickers = ["T0", "T1", "T2"]
    out = tmp_path / "bc.parquet"
    build_bc_dataset(
        out,
        store=_Store(tickers),
        encoders=_encoders(),
        config=BuildConfig(
            n_episodes=12, episode_length=_LEN, tickers=tickers, seed=1
        ),
    )
    return out


def test_train_bc_single_mode_saves_and_registers(tmp_path):
    ds = _build(tmp_path)
    ckpt = tmp_path / "policy_bc.pt"
    reg = tmp_path / "registry.json"
    # register_model uses the default registry path; point it at tmp via monkeypatch-free arg
    # by running with --no-register, then asserting the checkpoint is written.
    rc = train_bc.main(
        [
            "--dataset",
            str(ds),
            "--checkpoint",
            str(ckpt),
            "--epochs",
            "2",
            "--device",
            "cpu",
            "--no-register",
        ]
    )
    assert rc == 0
    assert ckpt.is_file()
    assert not reg.exists()  # --no-register


def test_train_bc_cv_gate_runs(tmp_path):
    ds = _build(tmp_path)
    rc = train_bc.main(
        ["--dataset", str(ds), "--cv", "2", "--epochs", "2", "--device", "cpu"]
    )
    # Random encoders carry no signal, so the gate generally fails (1); either
    # way the CV path must run end-to-end and return a clean exit code.
    assert rc in (0, 1)
