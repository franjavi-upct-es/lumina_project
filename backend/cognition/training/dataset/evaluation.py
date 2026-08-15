# backend/cognition/training/dataset/evaluation.py
"""Generalisation metrics + CV folds + acceptance gate for BC policies.

These answer the question the old row-split could not: *does the policy
generalise to data it was not trained on?* Metrics are reported per action
dimension and per ticker, against an always-flat baseline, and an acceptance
gate turns them into a pass/fail signal for CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from backend.cognition.training.dataset.loader import (
    LoadedBCDataset,
    Split,
    leave_tickers_out,
    walk_forward,
)
from backend.cognition.training.dataset.schema import ACTION_NAMES
from backend.config.constants import ACTION_DIM

_ZERO_TOL: float = 0.1  # |value| < tol → class 0 (flat); matches the BC trainer


def _sign_class(x: np.ndarray) -> np.ndarray:
    """Map values to {-1, 0, +1} with a dead-zone around 0."""
    return np.where(np.abs(x) < _ZERO_TOL, 0.0, np.sign(x))


@dataclass(slots=True)
class EvalReport:
    """Held-out metrics for one split."""

    accuracy: float  # mean sign-match across all action dims
    direction_accuracy: float  # the action[0] dim — the one that matters most
    per_dimension: dict[str, float]
    per_ticker: dict[str, float]  # direction accuracy by ticker
    baseline_accuracy: float  # always-flat predictor, all dims
    baseline_direction_accuracy: float
    n_val: int


def flat_baseline_accuracy(actions: np.ndarray) -> tuple[float, float]:
    """Accuracy of an always-flat predictor: ``(all_dims, direction_only)``."""
    target_cls = _sign_class(actions)
    all_dims = float((target_cls == 0).mean())
    direction = float((target_cls[:, 0] == 0).mean())
    return all_dims, direction


@torch.no_grad()
def _predict(
    policy, states: np.ndarray, device: str, batch_size: int = 512
) -> np.ndarray:
    """Deterministic policy actions for ``states`` → ``(N, ACTION_DIM)``."""
    policy = policy.to(device).eval()
    out: list[np.ndarray] = []
    for i in range(0, len(states), batch_size):
        xb = (
            torch.from_numpy(np.ascontiguousarray(states[i : i + batch_size]))
            .float()
            .to(device)
        )
        sampled, _v = policy.sample(xb, deterministic=True)
        out.append(sampled.action.cpu().numpy())
    return (
        np.concatenate(out, axis=0)
        if out
        else np.zeros((0, ACTION_DIM), np.float32)
    )


def evaluate_policy(
    policy,
    states: np.ndarray,
    actions: np.ndarray,
    tickers: np.ndarray | None = None,
    device: str = "cpu",
) -> EvalReport:
    """Score a trained policy on a held-out ``(states, actions)`` set."""
    pred = _predict(policy, states, device)
    pred_cls = _sign_class(pred)
    target_cls = _sign_class(actions)
    match = pred_cls == target_cls  # (N, ACTION_DIM)

    per_dim = {
        ACTION_NAMES[i]: float(match[:, i].mean()) for i in range(ACTION_DIM)
    }
    per_ticker: dict[str, float] = {}
    if tickers is not None:
        for tk in np.unique(tickers):
            m = tickers == tk
            per_ticker[str(tk)] = float(
                match[m, 0].mean()
            )  # direction acc per ticker
    base_all, base_dir = flat_baseline_accuracy(actions)
    return EvalReport(
        accuracy=float(match.mean()),
        direction_accuracy=float(match[:, 0].mean()),
        per_dimension=per_dim,
        per_ticker=per_ticker,
        baseline_accuracy=base_all,
        baseline_direction_accuracy=base_dir,
        n_val=len(states),
    )


# ----------------------------------------------------------------------
# CV folds
# ----------------------------------------------------------------------
def leave_tickers_out_folds(
    data: LoadedBCDataset, k: int, seed: int = 0
) -> list[Split]:
    """``k`` folds, each holding out a disjoint group of tickers."""
    tickers = np.unique(data.tickers)
    if k < 2 or k > len(tickers):
        raise ValueError(
            f"k must be in [2, n_tickers={len(tickers)}]; got {k}."
        )
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(tickers)
    groups = np.array_split(shuffled, k)
    return [leave_tickers_out(data, list(g)) for g in groups]


def walk_forward_folds(data: LoadedBCDataset, n_folds: int) -> list[Split]:
    """Expanding-window temporal folds split at evenly-spaced time quantiles."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1.")
    ts = np.sort(np.unique(data.timestamps))
    if ts.size < n_folds + 1:
        raise ValueError(
            f"Not enough distinct timestamps ({ts.size}) for {n_folds} folds."
        )
    splits: list[Split] = []
    for q in range(1, n_folds + 1):
        boundary = ts[int(ts.size * q / (n_folds + 1))]
        # to a python datetime for the walk_forward signature
        train_end = boundary.astype("datetime64[s]").astype("O")
        splits.append(walk_forward(data, train_end=train_end))
    return splits


# ----------------------------------------------------------------------
# Acceptance gate
# ----------------------------------------------------------------------
@dataclass(slots=True)
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def acceptance_gate(
    report: EvalReport,
    *,
    min_direction_margin: float = 0.05,
    max_overfit_gap: float = 0.25,
    train_direction_accuracy: float | None = None,
) -> GateResult:
    """Pass iff held-out direction accuracy beats the flat baseline by
    ``min_direction_margin`` and (when provided) the train→holdout direction gap
    is below ``max_overfit_gap``."""
    reasons: list[str] = []
    margin = report.direction_accuracy - report.baseline_direction_accuracy
    if margin < min_direction_margin:
        reasons.append(
            f"held-out direction acc {report.direction_accuracy:.3f} only beats "
            f"baseline {report.baseline_direction_accuracy:.3f} by {margin:.3f} "
            f"(< {min_direction_margin})"
        )
    if train_direction_accuracy is not None:
        gap = train_direction_accuracy - report.direction_accuracy
        if gap > max_overfit_gap:
            reasons.append(
                f"overfit: train direction acc {train_direction_accuracy:.3f} − "
                f"held-out {report.direction_accuracy:.3f} = {gap:.3f} (> {max_overfit_gap})"
            )
    return GateResult(passed=not reasons, reasons=reasons)
