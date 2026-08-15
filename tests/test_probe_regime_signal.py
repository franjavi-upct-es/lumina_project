# tests/test_probe_regime_signal.py
"""Unit tests for the regime-probe pure helpers (AUC + label construction)."""

from __future__ import annotations

import numpy as np

from scripts.probe_regime_signal import regime_labels, roc_auc


def test_auc_perfect_separation() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(y, scores) == 1.0


def test_auc_inverted_is_zero() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert roc_auc(y, scores) == 0.0


def test_auc_chance_for_constant_scores() -> None:
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])  # all ties -> 0.5
    assert roc_auc(y, scores) == 0.5


def test_auc_nan_when_single_class() -> None:
    assert np.isnan(roc_auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])))


def test_fwd_crash_label_fires_before_a_drawdown() -> None:
    # Calm, then a sharp 30% slide. The pre-crash steps should be labelled 1.
    rets = np.concatenate(
        [np.full(80, 0.001), np.full(40, -0.01), np.full(80, 0.001)]
    )
    labels = regime_labels(rets, crash_window=63, crash_threshold=0.10)
    crash = labels["fwd_crash"]
    # A point just before the slide foresees the drawdown; a calm point late does not.
    assert crash[70] == 1.0
    assert crash[160] == 0.0


def test_labels_are_nan_in_forward_tail() -> None:
    rets = np.full(200, 0.001)
    labels = regime_labels(rets, fwd_window=21, crash_window=63)
    assert np.isnan(labels["fwd_up"][-1])  # no forward window at the very end
    assert np.isnan(labels["fwd_crash"][-1])
