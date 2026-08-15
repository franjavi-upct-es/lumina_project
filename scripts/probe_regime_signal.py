# scripts/probe_regime_signal.py
"""Is market regime detectable in the encoded state? A linear/MLP probe.

The behaviour suite showed the allocation policy is blind to its inputs. Before
asking *why* (and whether a reward/architecture change could fix it), we test the
prerequisite: does the frozen 256-d ``market_state`` the encoders produce even
*contain* regime information a downstream policy could act on?

We freeze the encoder output and train small probes (a linear classifier and a
one-hidden-layer MLP) to read several market-regime targets off it, on a strictly
temporal train/test split with an embargo (no look-ahead leakage). If a probe beats
chance, the signal is present and the policy is throwing it away — a training
problem. If probes sit at chance, the *representation* is impoverished — and no
reward change would conjure perception that isn't there.

Targets
-------
* ``contemp_vol_high`` — is *current* realised volatility above its median?
  (sanity: does the state encode where we are at all?)
* ``fwd_vol_high``     — will the *next* month be high-volatility?
* ``fwd_crash``        — does a >10% drawdown of the index start in the next quarter?
  (the "see Lehman coming" test)
* ``fwd_up``           — is the next month's index return positive? (alpha test)

Usage
-----
    uv run python scripts/probe_regime_signal.py --tickers IBM XOM JNJ KO GE MCD
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch import nn

from backend.cognition.agent.runtime import pick_device
from backend.cognition.training.encoder_bundle import build_real_data_sources
from backend.config.logging import configure_logging
from backend.simulation.generators.portfolio_loader import (
    PortfolioEpisodeGenerator,
)

_TRAINED_UNIVERSE = ["IBM", "XOM", "JNJ", "KO", "GE", "MCD"]


# ----------------------------------------------------------------------
# Pure helpers (unit-tested).
# ----------------------------------------------------------------------
def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC (no sklearn dependency). 0.5 == chance."""
    y = np.asarray(y_true).astype(bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for ties.
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    sum_pos = ranks[y].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def regime_labels(
    index_rets: np.ndarray,
    *,
    vol_window: int = 21,
    fwd_window: int = 21,
    crash_window: int = 63,
    crash_threshold: float = 0.10,
) -> dict[str, np.ndarray]:
    """Build per-step regime labels from an equal-weight index return series.

    Returns float arrays aligned to ``index_rets`` (NaN where a forward window
    runs off the end — callers must mask those out).
    """
    t = len(index_rets)
    nan = np.full(t, np.nan)

    def _rolling_std(trailing: bool) -> np.ndarray:
        out = nan.copy()
        for i in range(t):
            lo, hi = (
                (max(0, i - vol_window + 1), i + 1)
                if trailing
                else (i, min(t, i + vol_window))
            )
            seg = index_rets[lo:hi]
            if seg.size >= max(5, vol_window // 2):
                out[i] = float(seg.std())
        return out

    trailing_vol = _rolling_std(trailing=True)
    forward_vol = _rolling_std(trailing=False)
    vol_med = np.nanmedian(trailing_vol)

    fwd_up = nan.copy()
    fwd_crash = nan.copy()
    for i in range(t):
        fhi = min(t, i + fwd_window)
        if fhi - i >= max(5, fwd_window // 2):
            fwd_up[i] = float(np.prod(1.0 + index_rets[i:fhi]) - 1.0 > 0)
        chi = min(t, i + crash_window)
        if chi - i >= max(10, crash_window // 2):
            path = np.cumprod(1.0 + index_rets[i:chi])
            peak = np.maximum.accumulate(path)
            max_dd = float(np.max(1.0 - path / np.maximum(peak, 1e-9)))
            fwd_crash[i] = float(max_dd > crash_threshold)

    return {
        "contemp_vol_high": (trailing_vol > vol_med).astype(float),
        "fwd_vol_high": (forward_vol > vol_med).astype(float),
        "fwd_crash": fwd_crash,
        "fwd_up": fwd_up,
    }


# ----------------------------------------------------------------------
# Probes.
# ----------------------------------------------------------------------
class _Linear(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _train_probe(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    *,
    epochs: int = 300,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
) -> np.ndarray:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Class-balanced BCE (regime labels are imbalanced, esp. crash).
    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_weight = torch.tensor(neg / max(pos, 1.0), device=y_tr.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x_tr), y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x_te)).cpu().numpy()


def _probe_target(
    feats: np.ndarray,
    label: np.ndarray,
    *,
    split: float,
    embargo: int,
    device: str,
    seed: int = 0,
) -> dict[str, Any]:
    valid = ~np.isnan(label)
    t = len(label)
    cut = int(t * split)
    train_idx = np.where(valid & (np.arange(t) < cut - embargo))[0]
    test_idx = np.where(valid & (np.arange(t) >= cut))[0]
    if train_idx.size < 50 or test_idx.size < 50:
        return {"error": "insufficient samples after masking"}

    mu = feats[train_idx].mean(axis=0)
    sd = feats[train_idx].std(axis=0) + 1e-6
    x_tr = torch.tensor(
        (feats[train_idx] - mu) / sd, dtype=torch.float32, device=device
    )
    x_te = torch.tensor(
        (feats[test_idx] - mu) / sd, dtype=torch.float32, device=device
    )
    y_tr = torch.tensor(label[train_idx], dtype=torch.float32, device=device)
    y_te = label[test_idx]

    torch.manual_seed(seed)
    lin_scores = _train_probe(
        _Linear(feats.shape[1]).to(device), x_tr, y_tr, x_te
    )
    torch.manual_seed(seed)
    mlp_scores = _train_probe(_MLP(feats.shape[1]).to(device), x_tr, y_tr, x_te)
    # Shuffled-label control: AUC must collapse to ~0.5 (no leakage).
    rng = np.random.default_rng(seed)
    y_shuf = torch.tensor(
        rng.permutation(label[train_idx]), dtype=torch.float32, device=device
    )
    torch.manual_seed(seed)
    ctrl_scores = _train_probe(
        _Linear(feats.shape[1]).to(device), x_tr, y_shuf, x_te
    )

    base_rate = float(y_te.mean())
    return {
        "test_samples": int(test_idx.size),
        "positive_rate": round(base_rate, 3),
        "linear_auc": round(roc_auc(y_te, lin_scores), 3),
        "mlp_auc": round(roc_auc(y_te, mlp_scores), 3),
        "shuffled_control_auc": round(roc_auc(y_te, ctrl_scores), 3),
    }


def _verdict(findings: dict[str, Any]) -> str:
    """Target-aware reading: separate *current-regime* perception from
    *foresight*. A target counts as detectable only when its best AUC clears
    0.6 *and* beats its own shuffled-label control by a margin (a control at or
    above the real probe means the split is artefact-driven, not signal)."""

    def best(t: str) -> float:
        v = findings.get(t, {})
        return max(v.get("linear_auc", 0.5), v.get("mlp_auc", 0.5))

    def detectable(t: str, floor: float = 0.6, margin: float = 0.06) -> bool:
        v = findings.get(t, {})
        return (
            best(t) >= floor
            and best(t) - v.get("shuffled_control_auc", 0.5) >= margin
        )

    cur = best("contemp_vol_high")
    crash = best("fwd_crash")
    current_ok = detectable("contemp_vol_high")
    foresight_ok = detectable("fwd_crash") or detectable("fwd_up")

    if current_ok and not foresight_ok:
        return (
            f"MIXED. The state encodes the CURRENT volatility regime (AUC {cur:.2f}, "
            "control clean) but cannot foresee crashes "
            f"(fwd_crash AUC {crash:.2f}, not above its shuffled control). So "
            "reactive risk-off — de-risking once volatility is already elevated — "
            "is learnable; predictive bubble/crash avoidance is NOT in the "
            "representation. The policy ignores even the reactive signal it has."
        )
    if foresight_ok:
        return (
            "Foresight signal present: crashes/returns are predictable from the "
            f"state (fwd_crash AUC {crash:.2f} above control) and the policy "
            "discards it — a training/reward problem worth fixing."
        )
    return (
        f"NONE. Neither current regime (AUC {cur:.2f}) nor foresight (AUC {crash:.2f}) "
        "is reliably readable: the representation is the bottleneck — no reward "
        "change conjures perception that isn't there. Fix the encoders/state first."
    )


# ----------------------------------------------------------------------
def _parse_args(argv):
    p = argparse.ArgumentParser(
        description="Probe regime signal in market_state."
    )
    p.add_argument("--tickers", nargs="+", default=_TRAINED_UNIVERSE)
    p.add_argument("--start", default="1970-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--split", type=float, default=0.7, help="Train fraction.")
    p.add_argument(
        "--embargo", type=int, default=63, help="Gap between splits."
    )
    p.add_argument(
        "--encoded-cache-dir",
        type=Path,
        default=Path("models/cache/encoded_windows"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/lifelong/experiments"),
    )
    p.add_argument("--device", default=None)
    p.add_argument("--encoder-device", default=None)
    return p.parse_args(argv)


def _parse_date(value):
    return (
        None
        if not value
        else datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    )


def main(argv=None) -> int:
    configure_logging()
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or pick_device()
    encoder_device = args.encoder_device or device

    store, encoders = build_real_data_sources(
        device, encoder_device=encoder_device
    )
    gen = PortfolioEpisodeGenerator(
        timescale_store=store,
        encoders=encoders,
        tickers=args.tickers,
        start=_parse_date(args.start),
        end=_parse_date(args.end),
        cache_dir=args.encoded_cache_dir,
        per_timestep_encoding=True,
    )
    ep = next(iter(gen))
    market_states = np.asarray(
        ep["market_states"], dtype=np.float32
    )  # (N,T,256)
    prices = np.asarray(ep["prices"], dtype=np.float64)  # (N,T)

    # Market-level features = cross-sectional mean state; index = equal-weight.
    feats = market_states.mean(axis=0)  # (T, 256)
    rets = np.where(
        prices[:, :-1] > 0,
        (prices[:, 1:] - prices[:, :-1]) / prices[:, :-1],
        0.0,
    )
    index_rets = np.concatenate([[0.0], rets.mean(axis=0)])  # (T,)
    labels = regime_labels(index_rets)

    logger.info(
        "Probing {} targets on {}-d states...", len(labels), feats.shape[1]
    )
    findings: dict[str, Any] = {
        target: _probe_target(
            feats, label, split=args.split, embargo=args.embargo, device=device
        )
        for target, label in labels.items()
    }

    findings["_interpretation"] = _verdict(findings)

    (args.output_dir / "regime_probe.json").write_text(
        json.dumps(findings, indent=2)
    )

    # `print` is allowed in scripts (ruff override).
    print("=" * 70)
    print("  Regime-signal probe on the encoded market_state")
    print("=" * 70)
    print(f"  {'target':<18}{'pos%':>6}{'linear':>9}{'mlp':>7}{'shuffled':>10}")
    for target, v in findings.items():
        if target.startswith("_") or "error" in v:
            continue
        print(
            f"  {target:<18}{v['positive_rate'] * 100:5.0f}%"
            f"{v['linear_auc']:>9}{v['mlp_auc']:>7}{v['shuffled_control_auc']:>10}"
        )
    print("-" * 70)
    print(f"  {findings['_interpretation']}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
