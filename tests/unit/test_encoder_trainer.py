"""Minute-bar encoder trainer: trains a 9-feature TFT+Nexus and writes
checkpoints that load cleanly through the same path ``--use-historical``
uses. No database required — DB access is faked.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch

import backend.cognition.training.encoder_bundle as encoder_bundle
from backend.config.settings import Settings
from backend.fusion.nexus import DeepFusionNexus
from backend.perception.temporal.tft_model import TemporalFusionTransformer
from backend.perception.temporal.trainer import (
    EncoderModel,
    EncoderTrainConfig,
    fetch_windows,
    save_encoders,
    train_encoders,
)


def _synthetic_windows(n: int, w: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """N varied (w, 9) feature windows with a weakly-predictable target."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, w, 9)).astype(np.float32)
    # Target correlates with the last close-ish channel so val MSE can drop.
    y = (x[:, -1, 3] * 0.01 + rng.normal(0, 0.002, n)).astype(np.float32)
    return x, y


def _fake_frame(n: int) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    close = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
    return pl.DataFrame(
        {
            "time": [
                datetime(2020, 1, 1, tzinfo=UTC) + timedelta(minutes=i)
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
    def __init__(self, frame: pl.DataFrame) -> None:
        self._frame = frame

    async def get_historical_window(self, ticker, start, end, freq="1m"):
        return self._frame


def test_fetch_windows_shapes_and_targets():
    config = EncoderTrainConfig(window_bars=16, horizon_bars=4, n_windows=8)
    store = _FakeStore(_fake_frame(config.window_bars + config.horizon_bars))
    x, y = asyncio.run(fetch_windows(store, config))  # type: ignore[arg-type]
    assert x.shape == (8, 16, 9)
    assert y.shape == (8,)
    assert np.isfinite(y).all()


def test_train_restores_best_and_reports_stats():
    x, y = _synthetic_windows(24)
    config = EncoderTrainConfig(
        window_bars=16, epochs=3, batch_size=8, patience=2, val_fraction=0.25
    )
    model, stats = train_encoders(x, y, config, device="cpu")
    assert isinstance(model, EncoderModel)
    assert stats["n_train"] + stats["n_val"] == 24
    assert np.isfinite(stats["best_val_mse"])


def test_saved_checkpoints_load_into_canonical_architecture(tmp_path):
    """The whole point: saved encoders must load into the default
    9-feature TFT / Nexus that the live + agent paths build."""
    x, y = _synthetic_windows(16)
    config = EncoderTrainConfig(
        window_bars=16, epochs=2, batch_size=8, val_fraction=0.25
    )
    model, _ = train_encoders(x, y, config, device="cpu")

    temporal = tmp_path / "temporal" / "best.pt"
    fusion = tmp_path / "fusion" / "best.pt"
    fusion_nexus = tmp_path / "fusion" / "best_nexus.pt"
    save_encoders(
        model,
        metadata={"kind": "minute_bar_encoder", "num_features": 9},
        temporal_path=temporal,
        fusion_path=fusion,
        fusion_nexus_path=fusion_nexus,
        backup=False,
    )

    # Fresh default-architecture modules must accept the weights.
    fresh_tft = TemporalFusionTransformer()
    assert fresh_tft.num_features == 9
    fresh_tft.load_state_dict(torch.load(temporal, weights_only=True)["model"])

    fresh_nexus = DeepFusionNexus()
    fresh_nexus.load_state_dict(torch.load(fusion_nexus, weights_only=True))
    fresh_nexus.load_state_dict(torch.load(fusion, weights_only=True)["model"])


def test_encoder_bundle_loads_freshly_trained_checkpoints(
    tmp_path, monkeypatch
):
    """End-to-end: load_encoder_bundle (the --use-historical entrypoint)
    accepts the trainer's output."""
    x, y = _synthetic_windows(16)
    config = EncoderTrainConfig(
        window_bars=16, epochs=1, batch_size=8, val_fraction=0.25
    )
    model, _ = train_encoders(x, y, config, device="cpu")

    temporal = tmp_path / "temporal" / "best.pt"
    fusion = tmp_path / "fusion" / "best.pt"
    fusion_nexus = tmp_path / "fusion" / "best_nexus.pt"
    save_encoders(
        model,
        metadata={"num_features": 9},
        temporal_path=temporal,
        fusion_path=fusion,
        fusion_nexus_path=fusion_nexus,
        backup=False,
    )

    monkeypatch.setattr(encoder_bundle, "_TFT_CHECKPOINT", temporal)
    monkeypatch.setattr(
        encoder_bundle, "_NEXUS_CHECKPOINT_CANDIDATES", (fusion, fusion_nexus)
    )

    bundle = encoder_bundle.load_encoder_bundle(
        "cpu", Settings(ALLOW_RANDOM_MODELS=False)
    )
    assert bundle["tft"].num_features == 9
    # And it actually runs on a (1, T, 9) window.
    out, _ = bundle["tft"](torch.randn(1, 16, 9))
    assert out.shape[0] == 1


def test_encoder_bundle_rejects_stale_feature_schema(tmp_path, monkeypatch):
    """A 5-feature (stale) checkpoint must raise a clear, actionable error."""
    stale = TemporalFusionTransformer(
        num_features=5, feature_names=[f"f{i}" for i in range(5)]
    )
    path = tmp_path / "temporal" / "best.pt"
    path.parent.mkdir(parents=True)
    torch.save({"model": stale.state_dict()}, path)

    monkeypatch.setattr(encoder_bundle, "_TFT_CHECKPOINT", path)
    with pytest.raises(RuntimeError, match="5 input features"):
        encoder_bundle.load_encoder_bundle(
            "cpu", Settings(ALLOW_RANDOM_MODELS=False)
        )


def test_build_real_data_sources_places_encoders_on_encoder_device(
    tmp_path, monkeypatch
):
    """The encoder/agent device split: encoders load onto ``encoder_device``
    (CPU here, to free VRAM for the agent) independent of the agent device."""
    monkeypatch.setattr(
        encoder_bundle, "_TFT_CHECKPOINT", tmp_path / "absent_tft.pt"
    )
    monkeypatch.setattr(
        encoder_bundle,
        "_NEXUS_CHECKPOINT_CANDIDATES",
        (tmp_path / "absent1.pt", tmp_path / "absent2.pt"),
    )
    # Avoid opening a real DB connection; we only assert encoder placement.
    monkeypatch.setattr(encoder_bundle, "get_timescale_store", lambda: object())

    _store, encoders = encoder_bundle.build_real_data_sources(
        "cpu", Settings(ALLOW_RANDOM_MODELS=True), encoder_device="cpu"
    )
    assert encoders
    assert all(
        next(m.parameters()).device.type == "cpu" for m in encoders.values()
    )
