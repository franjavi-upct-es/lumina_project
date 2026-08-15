# backend/cognition/training/dataset/loader.py
"""Load a BC dataset and produce leak-free splits.

The whole point of the rebuild is that splits answer real questions:

* :func:`leave_tickers_out` — hold out *entire tickers* (unseen-ticker test).
* :func:`walk_forward` — hold out a *future time slice* (temporal generalisation).

Both are checked for leakage (:func:`assert_no_leakage`). Standardisation stats
are fit on the **training** split only, never the held-out one. The encoder
fingerprint in the manifest is verified against the live encoders so a dataset
built with different encoder weights can't be trained on by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from loguru import logger

from backend.cognition.training.dataset import schema
from backend.cognition.training.dataset.schema import (
    DatasetManifest,
    NormalizationStats,
)


@dataclass(slots=True)
class LoadedBCDataset:
    """In-memory BC dataset with provenance columns."""

    states: np.ndarray  # (N, STATE_DIM) float32
    actions: np.ndarray  # (N, ACTION_DIM) float32
    weights: np.ndarray  # (N,) float32
    tickers: np.ndarray  # (N,) <U.. / object
    timestamps: np.ndarray  # (N,) datetime64
    regimes: np.ndarray  # (N,) int
    manifest: DatasetManifest

    def __len__(self) -> int:
        return self.states.shape[0]

    def subset(self, idx: np.ndarray) -> LoadedBCDataset:
        return LoadedBCDataset(
            states=self.states[idx],
            actions=self.actions[idx],
            weights=self.weights[idx],
            tickers=self.tickers[idx],
            timestamps=self.timestamps[idx],
            regimes=self.regimes[idx],
            manifest=self.manifest,
        )


@dataclass(slots=True)
class Split:
    """Row indices for a train/validation split."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    kind: str
    detail: str = ""


def load_bc_dataset(path: Path | str) -> LoadedBCDataset:
    """Read a dataset Parquet + its manifest sidecar."""
    path = Path(path)
    df = pl.read_parquet(path)
    manifest = DatasetManifest.read(path)
    states = np.asarray(df[schema.COL_STATE].to_numpy(), dtype=np.float32)
    actions = np.asarray(df[schema.COL_ACTION].to_numpy(), dtype=np.float32)
    return LoadedBCDataset(
        states=states,
        actions=actions,
        weights=df[schema.COL_WEIGHT].to_numpy().astype(np.float32),
        tickers=df[schema.COL_TICKER].to_numpy(),
        timestamps=df[schema.COL_TIMESTAMP].to_numpy(),
        regimes=df[schema.COL_REGIME].to_numpy().astype(np.int64),
        manifest=manifest,
    )


# ----------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------
def leave_tickers_out(data: LoadedBCDataset, val_tickers: list[str]) -> Split:
    """Hold out *all* rows whose ticker is in ``val_tickers``."""
    val_set = set(val_tickers)
    present = set(np.unique(data.tickers).tolist())
    missing = val_set - present
    if missing:
        raise ValueError(
            f"val_tickers {sorted(missing)} not present in dataset {sorted(present)}."
        )
    in_val = np.isin(data.tickers, list(val_set))
    split = Split(
        train_idx=np.flatnonzero(~in_val),
        val_idx=np.flatnonzero(in_val),
        kind="leave_tickers_out",
        detail=f"val_tickers={sorted(val_set)}",
    )
    assert_no_leakage(data, split)
    return split


def walk_forward(
    data: LoadedBCDataset, train_end: datetime, val_end: datetime | None = None
) -> Split:
    """Train on rows ``timestamp <= train_end``; validate on the next slice.

    ``val_end`` optionally bounds the validation window; otherwise validation is
    everything after ``train_end``.
    """
    ts = data.timestamps.astype("datetime64[s]")
    te = np.datetime64(train_end.replace(tzinfo=None), "s")
    train_mask = ts <= te
    val_mask = ts > te
    if val_end is not None:
        val_mask &= ts <= np.datetime64(val_end.replace(tzinfo=None), "s")
    split = Split(
        train_idx=np.flatnonzero(train_mask),
        val_idx=np.flatnonzero(val_mask),
        kind="walk_forward",
        detail=f"train_end={train_end.isoformat()}",
    )
    assert_no_leakage(data, split)
    return split


def assert_no_leakage(data: LoadedBCDataset, split: Split) -> None:
    """Raise if a split leaks across its held-out boundary."""
    if split.train_idx.size == 0 or split.val_idx.size == 0:
        raise ValueError(
            f"{split.kind} split produced an empty side "
            f"(train={split.train_idx.size}, val={split.val_idx.size}); "
            f"check the split parameters ({split.detail})."
        )
    if split.kind == "leave_tickers_out":
        overlap = set(data.tickers[split.train_idx].tolist()) & set(
            data.tickers[split.val_idx].tolist()
        )
        if overlap:
            raise AssertionError(
                f"Ticker leakage across split: {sorted(overlap)}"
            )
    elif split.kind == "walk_forward":
        train_max = data.timestamps[split.train_idx].max()
        val_min = data.timestamps[split.val_idx].min()
        if not train_max < val_min:
            raise AssertionError(
                f"Temporal leakage: train_max={train_max} >= val_min={val_min}."
            )


# ----------------------------------------------------------------------
# Normalisation (train-only) + dedup + fingerprint guard
# ----------------------------------------------------------------------
def fit_normalization(train_states: np.ndarray) -> NormalizationStats:
    """Per-feature mean/std fit on the training split only. Zero-var → std 1."""
    mean = train_states.mean(axis=0)
    std = train_states.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return NormalizationStats(
        mean=mean.astype(float).tolist(), std=std.astype(float).tolist()
    )


def apply_normalization(
    states: np.ndarray, stats: NormalizationStats
) -> np.ndarray:
    mean = np.asarray(stats.mean, dtype=np.float32)
    std = np.asarray(stats.std, dtype=np.float32)
    return ((states - mean) / std).astype(np.float32)


def dedup_indices(data: LoadedBCDataset, decimals: int = 5) -> np.ndarray:
    """Indices of the first occurrence of each unique (state, action) row.

    Near-duplicates (identical to ``decimals`` places) collapse to one — guards
    against the same window being sampled repeatedly inflating a ticker's mass.
    """
    keys = np.concatenate(
        [np.round(data.states, decimals), np.round(data.actions, decimals)],
        axis=1,
    )
    _unique, first_idx = np.unique(keys, axis=0, return_index=True)
    return np.sort(first_idx)


def check_encoder_fingerprint(
    manifest: DatasetManifest, encoders: dict[str, Any], *, strict: bool = True
) -> bool:
    """Verify the dataset was built with the live encoders.

    Returns ``True`` on match. On mismatch, raises (``strict``) or warns and
    returns ``False`` — a mismatch means the 256-d states were produced by
    different encoder weights and the dataset is stale.
    """
    from backend.simulation.generators.scenario_loader import (
        _encoder_fingerprint,
    )

    live = _encoder_fingerprint(encoders)
    if live == manifest.encoder_fingerprint:
        return True
    msg = (
        f"Encoder fingerprint mismatch: dataset was built with "
        f"{manifest.encoder_fingerprint!r} but live encoders are {live!r}. The "
        "states are stale — rebuild the dataset with scripts/build_bc_dataset.py."
    )
    if strict:
        raise RuntimeError(msg)
    logger.warning(msg)
    return False
