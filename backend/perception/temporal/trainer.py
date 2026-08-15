# backend/perception/temporal/trainer.py
"""OHLCV encoder trainer for the agent's real-data path.

The Spartan curriculum's ``--use-historical`` mode replays ``ohlcv_1m``
windows through a *frozen* TFT + Deep Fusion Nexus to recover the 256-D
``market_state`` sequence (see
:meth:`backend.simulation.generators.scenario_loader.HistoricalEpisodeGenerator._encode_window`).
That path needs encoders trained on the **canonical 9-feature schema**
produced by
:func:`backend.perception.temporal.preprocessor.preprocess_ohlcv_window`.

The only other encoder trainer in the repo (``article_simulation``) is a
daily pipeline with its own hardcoded **5-feature** OHLCV schema, so its
checkpoints are incompatible with the live/agent 9-feature path. This
module fills that gap: it trains a 9-feature TFT + Nexus directly on
``ohlcv_1m`` data and writes the checkpoints the live services and the
agent's real-mode generator load (``models/temporal/best.pt`` and
``models/fusion/best.pt`` / ``best_nexus.pt``).

Bar cadence
===========
``--freq`` selects the cadence and ``--window-bars`` / ``--horizon-bars``
are bar counts, so the same code trains a daily or an intraday encoder.
The repo's ``ohlcv_1m`` table currently holds **daily** bars, so the
defaults are daily (``--freq 1d``, a 240-bar ≈ 1-year window).

Objective
=========
Self-supervised forward-return regression: encode a ``window_bars`` OHLCV
window and predict the realised return ``horizon_bars`` ahead. Only the
encoder *latent* is kept downstream — the return head is a training
scaffold that shapes a price-predictive ``market_state``. The Nexus is
trained with **zero** semantic and graph inputs, exactly how the agent's
real-mode generator feeds it (``_encode_window`` zeros both).

Usage
=====
    uv run python -m backend.perception.temporal.trainer \
        --tickers ^GSPC --freq 1d --window-bars 240 --horizon-bars 5 \
        --n-windows 2000 --epochs 30

Run against a populated TimescaleDB. Existing checkpoints are backed up to
``models/backups/encoder_retrain_<ts>/`` before being overwritten.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from backend.config.constants import (
    DIM_GRAPH,
    DIM_SEMANTIC,
    NEXUS_OUTPUT_DIM,
)
from backend.data_engine.storage.timescale import (
    _BUCKET_MAP,
    Frequency,
    TimescaleStore,
    get_timescale_store,
)
from backend.fusion.nexus import DeepFusionNexus
from backend.perception.temporal.preprocessor import preprocess_ohlcv_window
from backend.perception.temporal.tft_model import TemporalFusionTransformer

_TEMPORAL_CKPT: Path = Path("models/temporal/best.pt")
_FUSION_CKPT: Path = Path("models/fusion/best.pt")
_FUSION_NEXUS_CKPT: Path = Path("models/fusion/best_nexus.pt")
_BACKUP_ROOT: Path = Path("models/backups")

_NUM_FEATURES: int = 9


@dataclass
class EncoderTrainConfig:
    """Configuration for an encoder training run.

    ``freq`` selects the bar cadence; ``window_bars`` / ``horizon_bars`` are
    counts of bars (not minutes), so the same code trains a daily encoder
    (``freq="1d"``, 240 daily bars ≈ 1 trading year) or an intraday one.
    The repo's ``ohlcv_1m`` table currently holds **daily** bars, hence the
    daily defaults.
    """

    tickers: list[str] = field(default_factory=lambda: ["^GSPC"])
    start: datetime = datetime(1990, 1, 1, tzinfo=UTC)
    end: datetime = datetime(2026, 1, 1, tzinfo=UTC)
    freq: Frequency = "1d"
    window_bars: int = 240  # feature window length, in bars
    horizon_bars: int = 5  # forward-return target horizon, in bars
    n_windows: int = 2000
    fetch_slack: float = (
        1.7  # widen the calendar fetch to clear weekends/holidays
    )
    val_fraction: float = 0.2
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 5
    seed: int = 12345


def _pick_device(explicit: str | None = None) -> str:
    """Return ``cuda`` only when a minimal CUDA probe succeeds.

    Mirrors ``runtime.pick_device``: some dev GPUs (e.g. Blackwell sm_120)
    report available but aren't in the installed torch wheel's kernel set,
    so we probe before committing to CUDA.
    """
    if explicit:
        return explicit
    if not torch.cuda.is_available():
        return "cpu"
    try:
        torch.zeros(1, device="cuda") + 1
        return "cuda"
    except RuntimeError as exc:
        logger.warning(
            "CUDA reports available but probe failed ({}); using CPU.", exc
        )
        return "cpu"


def _git_commit_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class EncoderModel(nn.Module):
    """TFT + Nexus + return head, with semantic/graph zeroed.

    The forward returns ``(pred_return, market_state)``. Downstream only
    ``market_state`` (and the frozen ``tft``/``nexus`` weights) are kept.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tft = TemporalFusionTransformer()  # 9-feature default schema
        self.nexus = DeepFusionNexus()
        self.return_head = nn.Linear(NEXUS_OUTPUT_DIM, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        price_emb, _ = self.tft(x)
        b = x.size(0)
        semantic = torch.zeros(
            (b, DIM_SEMANTIC), dtype=x.dtype, device=x.device
        )
        graph = torch.zeros((b, DIM_GRAPH), dtype=x.dtype, device=x.device)
        state = self.nexus(price_emb, semantic, graph)["market_state"]
        return self.return_head(state).squeeze(-1), state


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
async def fetch_windows(
    store: TimescaleStore, config: EncoderTrainConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n_windows`` OHLCV windows + forward-return targets.

    Returns ``(X, y)`` where ``X`` is ``(N, window_bars, 9)`` and ``y``
    is ``(N,)`` raw forward returns. Windows are returned **time-sorted**
    by start so the caller can make a leak-free chronological train/val
    split. Pulls each window with a single bounded query (broad aggregate
    queries can exhaust the local Timescale shared-memory segment). The
    calendar fetch is widened by ``fetch_slack`` so that, after weekends
    and holidays, at least ``window_bars + horizon_bars`` bars are present.
    """
    rng = np.random.default_rng(config.seed)
    interval = _BUCKET_MAP[config.freq]
    span_bars = config.window_bars + config.horizon_bars
    fetch_span = interval * int(span_bars * config.fetch_slack)
    max_start = config.end - fetch_span
    seconds_range = max(int((max_start - config.start).total_seconds()), 1)

    feats: list[np.ndarray] = []
    targets: list[float] = []
    starts: list[datetime] = []
    max_attempts = config.n_windows * 8
    attempts = 0
    while len(feats) < config.n_windows and attempts < max_attempts:
        attempts += 1
        ticker = str(rng.choice(config.tickers))
        start_at = config.start + timedelta(
            seconds=int(rng.integers(0, seconds_range))
        )
        df = await store.get_historical_window(
            ticker, start_at, start_at + fetch_span, freq=config.freq
        )
        # Need the full feature window plus the forward-return horizon.
        if df.height < span_bars:
            continue
        try:
            x = preprocess_ohlcv_window(
                df.head(config.window_bars), ticker
            ).numpy()
        except (ValueError, AssertionError):
            continue
        if x.shape[0] != config.window_bars:
            continue
        close = df.select("close").to_numpy().squeeze(-1).astype(np.float64)
        entry = close[config.window_bars - 1]
        exit_price = close[config.window_bars - 1 + config.horizon_bars]
        if entry <= 0 or not np.isfinite(entry) or not np.isfinite(exit_price):
            continue
        feats.append(x.astype(np.float32))
        targets.append(float((exit_price - entry) / entry))
        starts.append(start_at)

    if not feats:
        return (
            np.empty((0, config.window_bars, _NUM_FEATURES), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    order = sorted(range(len(starts)), key=starts.__getitem__)
    x_arr = np.stack([feats[i] for i in order]).astype(np.float32)
    y_arr = np.asarray([targets[i] for i in order], dtype=np.float32)
    logger.info(
        "Fetched {} windows ({} attempts) across {} ticker(s).",
        len(feats),
        attempts,
        len(config.tickers),
    )
    return x_arr, y_arr


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def _eval_mse(
    model: EncoderModel,
    x: torch.Tensor,
    y: torch.Tensor,
    device: str,
    batch_size: int,
) -> float:
    """Batched MSE over a (already-standardised) eval set."""
    model.eval()
    total = 0.0
    loss_fn = nn.MSELoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i : i + batch_size].to(device)
            yb = y[i : i + batch_size].to(device)
            pred, _ = model(xb)
            total += loss_fn(pred, yb).item()
    return total / max(len(x), 1)


def train_encoders(
    x: np.ndarray,
    y: np.ndarray,
    config: EncoderTrainConfig,
    device: str,
) -> tuple[EncoderModel, dict[str, float]]:
    """Train the encoder stack with early-stop + best-state restore.

    ``x``/``y`` must be time-sorted (see :func:`fetch_windows`); the
    validation split is the chronological tail to avoid look-ahead leakage.
    Targets are standardised on the training split for stable optimisation.
    Returns ``(model, stats)`` with the **best** weights restored.
    """
    if len(x) < 4:
        raise ValueError(f"Need at least 4 windows to train; got {len(x)}.")
    torch.manual_seed(config.seed)

    n_val = max(1, int(len(x) * config.val_fraction))
    x_tr, y_tr = x[:-n_val], y[:-n_val]
    x_val, y_val = x[-n_val:], y[-n_val:]

    mu = float(y_tr.mean())
    sigma = float(y_tr.std()) or 1.0
    yt_tr = torch.from_numpy(((y_tr - mu) / sigma).astype(np.float32))
    yt_val = torch.from_numpy(((y_val - mu) / sigma).astype(np.float32))
    xt_tr = torch.from_numpy(x_tr)
    xt_val = torch.from_numpy(x_val)

    model = EncoderModel().to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    bad_evals = 0
    best_epoch = 0

    for epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(len(xt_tr))
        running = 0.0
        for i in range(0, len(perm), config.batch_size):
            idx = perm[i : i + config.batch_size]
            xb = xt_tr[idx].to(device)
            yb = yt_tr[idx].to(device)
            opt.zero_grad()
            pred, _ = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        train_mse = running / max(len(xt_tr), 1)
        val_mse = _eval_mse(model, xt_val, yt_val, device, config.batch_size)
        logger.info(
            "epoch {}/{}  train_mse={:.5f}  val_mse={:.5f}",
            epoch + 1,
            config.epochs,
            train_mse,
            val_mse,
        )
        if val_mse < best_val - 1e-6:
            best_val = val_mse
            best_epoch = epoch + 1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            bad_evals = 0
        else:
            bad_evals += 1
            if bad_evals >= config.patience:
                logger.info(
                    "Early stop at epoch {} (best epoch {}).",
                    epoch + 1,
                    best_epoch,
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:  # pragma: no cover - only if every eval was non-finite
        logger.warning("No eval improved; keeping last weights.")

    stats = {
        "best_val_mse": best_val,
        "best_epoch": float(best_epoch),
        "target_mean": mu,
        "target_std": sigma,
        "n_train": float(len(x_tr)),
        "n_val": float(len(x_val)),
    }
    return model, stats


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------
def _backup_existing(paths: list[Path]) -> Path | None:
    """Copy any existing checkpoints to a timestamped backup dir."""
    existing = [p for p in paths if p.is_file()]
    if not existing:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = _BACKUP_ROOT / f"encoder_retrain_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for p in existing:
        shutil.copy2(p, backup_dir / p.name)
    logger.info(
        "Backed up {} existing checkpoint(s) to {}", len(existing), backup_dir
    )
    return backup_dir


def save_encoders(
    model: EncoderModel,
    *,
    metadata: dict[str, Any],
    temporal_path: Path = _TEMPORAL_CKPT,
    fusion_path: Path = _FUSION_CKPT,
    fusion_nexus_path: Path = _FUSION_NEXUS_CKPT,
    backup: bool = True,
) -> None:
    """Write the encoder checkpoints in the format the loaders expect.

    Matches ``article_simulation``'s on-disk layout so
    ``encoder_bundle`` / ``inference`` load them unchanged:
    a wrapped ``{"model": state_dict, "metadata": ...}`` for the TFT and
    fusion bundle, plus a plain ``state_dict`` at ``best_nexus.pt``.
    """
    for p in (temporal_path, fusion_path, fusion_nexus_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    if backup:
        _backup_existing([temporal_path, fusion_path, fusion_nexus_path])

    torch.save(
        {"model": model.tft.state_dict(), "metadata": metadata}, temporal_path
    )
    torch.save(
        {
            "model": model.nexus.state_dict(),
            "return_head": model.return_head.state_dict(),
            "metadata": metadata,
        },
        fusion_path,
    )
    torch.save(model.nexus.state_dict(), fusion_nexus_path)
    logger.success(
        "Saved encoders: {} (TFT), {} + {} (Nexus).",
        temporal_path,
        fusion_path,
        fusion_nexus_path,
    )


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train TFT+Nexus encoders on OHLCV bars."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Tickers to train on. Omit to use every ticker present in ohlcv_1m.",
    )
    parser.add_argument(
        "--start", type=_parse_date, default=_parse_date("1990-01-01")
    )
    parser.add_argument(
        "--end", type=_parse_date, default=_parse_date("2026-01-01")
    )
    parser.add_argument(
        "--freq", choices=["1m", "5m", "1h", "1d"], default="1d"
    )
    parser.add_argument(
        "--window-bars", type=int, default=240, help="Feature window, in bars."
    )
    parser.add_argument(
        "--horizon-bars",
        type=int,
        default=5,
        help="Forward-return horizon, bars.",
    )
    parser.add_argument("--n-windows", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", default=None, help="Force a device; default probes CUDA."
    )
    parser.add_argument(
        "--no-backup", action="store_true", help="Don't back up existing ckpts."
    )
    args = parser.parse_args(argv)

    config = EncoderTrainConfig(
        tickers=args.tickers or ["^GSPC"],
        start=args.start,
        end=args.end,
        freq=args.freq,
        window_bars=args.window_bars,
        horizon_bars=args.horizon_bars,
        n_windows=args.n_windows,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    device = _pick_device(args.device)
    store = get_timescale_store()

    # Discover the full ticker universe when none is given. Discovery and the
    # window fetch must share one event loop: the asyncpg pool binds to the
    # loop that first creates it, so a separate ``asyncio.run`` for discovery
    # would orphan the pool. We fold both into a single coroutine.
    async def _discover_and_fetch() -> tuple[np.ndarray, np.ndarray]:
        if args.tickers is None:
            discovered = await store.list_tickers()
            if discovered:
                config.tickers = discovered
                logger.info(
                    "Training encoders on all {} ticker(s) in ohlcv_1m.",
                    len(discovered),
                )
            else:
                logger.warning(
                    "No tickers found in ohlcv_1m; falling back to {}.",
                    config.tickers,
                )
        logger.info(
            "Training encoders on {} (tickers={})", device, config.tickers
        )
        return await fetch_windows(store, config)

    x, y = asyncio.run(_discover_and_fetch())
    if len(x) == 0:
        raise RuntimeError(
            "No training windows fetched. Check that TimescaleDB is populated and the "
            "--tickers / --start / --end range overlaps available ohlcv_1m data."
        )

    model, stats = train_encoders(x, y, config, device)

    metadata: dict[str, Any] = {
        "kind": "ohlcv_encoder",
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_hash(),
        "num_features": _NUM_FEATURES,
        "tickers": config.tickers,
        "freq": config.freq,
        "window_bars": config.window_bars,
        "horizon_bars": config.horizon_bars,
        "device": device,
        "stats": stats,
    }
    save_encoders(model, metadata=metadata, backup=not args.no_backup)
    logger.success(
        "Encoder training complete. best_val_mse={:.5f}", stats["best_val_mse"]
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
