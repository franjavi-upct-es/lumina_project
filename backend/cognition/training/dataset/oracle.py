# backend/cognition/training/dataset/oracle.py
"""Deterministic oracle policies that label BC episodes.

An oracle maps an episode's ``prices`` (and, optionally, its market states) to a
per-step action vector in the env's 4-D vocabulary
(``direction, urgency, sizing, stop``; see ``base_env``). Pulling this out of
``trainer._build_expert_trajectories`` makes the label source explicit,
deterministic, swappable, and recorded in the dataset manifest.

Action convention
=================
The env executes ``target_position = direction * size_factor`` where
``size_factor = (action[2] + 1) / 2``. To target a position ``signal * f`` (with
``f`` in ``[0, 1]``) we set ``direction = signal`` and ``action[2] = 2f - 1``.
Urgency and stop default to neutral (0.0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.cognition.training.dataset.schema import OracleSpec
from backend.config.constants import ACTION_DIM


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    """Causal EMA seeded at the first sample (no look-ahead)."""
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, x.size):
        out[t] = alpha * x[t] + (1.0 - alpha) * out[t - 1]
    return out


def _size_action_from_fraction(f: float) -> float:
    """Map a target size fraction in [0, 1] to the raw action[2] in [-1, 1]."""
    return float(np.clip(2.0 * f - 1.0, -1.0, 1.0))


@dataclass(frozen=True)
class MACrossoverOracle:
    """Fractional-Kelly moving-average crossover.

    ``signal = sign(EMA_fast - EMA_slow)`` sets the direction; the position is
    sized at ``kelly_fraction`` of full. Everything is causal, so the label at
    step ``t`` uses only prices up to ``t``.
    """

    name: str = "ma_crossover"
    fast: int = 10
    slow: int = 30
    kelly_fraction: float = 0.5

    def spec(self) -> OracleSpec:
        return OracleSpec(
            name=self.name,
            params={
                "fast": float(self.fast),
                "slow": float(self.slow),
                "kelly_fraction": float(self.kelly_fraction),
            },
        )

    def actions(self, prices: np.ndarray) -> np.ndarray:
        """Return ``(T, ACTION_DIM)`` oracle actions for a price series."""
        prices = np.asarray(prices, dtype=np.float64).reshape(-1)
        t = prices.shape[0]
        out = np.zeros((t, ACTION_DIM), dtype=np.float32)
        if t == 0:
            return out
        signal = np.sign(
            _ema(prices, self.fast) - _ema(prices, self.slow)
        ).astype(np.float32)
        out[:, 0] = signal  # direction
        out[:, 2] = _size_action_from_fraction(self.kelly_fraction)  # sizing
        return out


@dataclass(frozen=True)
class MomentumOracle:
    """Sign-of-recent-return momentum, sized at ``kelly_fraction``."""

    name: str = "momentum"
    lookback: int = 5
    kelly_fraction: float = 0.5

    def spec(self) -> OracleSpec:
        return OracleSpec(
            name=self.name,
            params={
                "lookback": float(self.lookback),
                "kelly_fraction": float(self.kelly_fraction),
            },
        )

    def actions(self, prices: np.ndarray) -> np.ndarray:
        prices = np.asarray(prices, dtype=np.float64).reshape(-1)
        t = prices.shape[0]
        out = np.zeros((t, ACTION_DIM), dtype=np.float32)
        if t == 0:
            return out
        k = self.lookback
        past = np.concatenate([np.full(k, prices[0]), prices])[
            :t
        ]  # shift by k, causal
        signal = np.sign(prices - past).astype(np.float32)
        out[:, 0] = signal
        out[:, 2] = _size_action_from_fraction(self.kelly_fraction)
        return out


_ORACLES = {
    MACrossoverOracle.name: MACrossoverOracle,
    MomentumOracle.name: MomentumOracle,
}


def get_oracle(name: str, **params: float):
    """Construct a named oracle. Raises ``KeyError`` on an unknown name."""
    if name not in _ORACLES:
        raise KeyError(
            f"Unknown oracle '{name}'. Available: {sorted(_ORACLES)}"
        )
    # Coerce int-like params for the dataclasses that expect ints.
    cls = _ORACLES[name]
    coerced: dict[str, float | int] = {}
    for key, val in params.items():
        coerced[key] = int(val) if key in {"fast", "slow", "lookback"} else val
    return cls(**coerced)
