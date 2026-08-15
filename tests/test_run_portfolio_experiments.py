# tests/test_run_portfolio_experiments.py
"""Unit tests for the portfolio behaviour-suite simulation core.

These pin the *simulation maths* — pure functions with a fake allocator, no DB or
real model — so the experiments faithfully reflect portfolio dynamics (rebalance,
drift, equal-weight benchmark, drawdown).
"""

from __future__ import annotations

import numpy as np

from scripts.run_portfolio_experiments import (
    _equal_weight_curve,
    _max_drawdown,
    _simulate,
)


class _UniformAllocator:
    """Stand-in allocator that always targets equal-weight (the real model)."""

    def __init__(self, tickers: list[str]) -> None:
        self.tickers = tickers

    def allocate(self, market_states, **_kw) -> dict:
        n = market_states.shape[0]
        return {"weights": {t: 1.0 / n for t in self.tickers}}


def _prices(n: int, t: int) -> np.ndarray:
    # Asset 0 compounds fastest -> under buy-and-hold it should dominate.
    base = np.linspace(1.0, 2.0, t)
    return np.stack([base ** (1.0 + i) for i in range(n)]) * 100.0


def test_simulate_shapes_and_equity_tracking() -> None:
    n, t = 3, 50
    prices = _prices(n, t)
    ms = np.zeros((n, t, 256), dtype=np.float32)
    alloc = _UniformAllocator([f"A{i}" for i in range(n)])
    sim = _simulate(alloc, prices, ms, cost_bps=0.0)
    assert sim["weights_hist"].shape == (t, n)
    assert sim["equity_curve"].shape == (t,)
    assert sim["port_rets"].shape == (t - 1,)
    assert sim["equity_curve"][-1] > sim["equity_curve"][0]  # market rose


def test_buy_and_hold_lets_winner_dominate() -> None:
    """Hold mode never rebalances → the fastest grower takes over the weight."""
    n, t = 3, 80
    prices = _prices(n, t)
    ms = np.zeros((n, t, 256), dtype=np.float32)
    uniform = np.full(n, 1.0 / n)
    hold = _simulate(None, prices, ms, initial_weights=uniform, hold=True)
    # The fastest grower (last asset) should take over the weight under hold.
    final_w = hold["weights_hist"][-1]
    assert int(np.argmax(final_w)) == n - 1
    assert final_w.max() > 1.0 / n + 0.1


def test_model_rebalances_back_to_uniform() -> None:
    """Rebalancing every step keeps realised weights near equal-weight."""
    n, t = 4, 60
    prices = _prices(n, t)
    ms = np.zeros((n, t, 256), dtype=np.float32)
    alloc = _UniformAllocator([f"A{i}" for i in range(n)])
    skewed = np.array([1.0, 0.0, 0.0, 0.0])
    sim = _simulate(alloc, prices, ms, initial_weights=skewed, cost_bps=0.0)
    uniform = np.full(n, 1.0 / n)
    # After the first rebalance the realised weights collapse toward uniform.
    assert np.abs(sim["weights_hist"][1] - uniform).sum() < 0.05


def test_max_drawdown_and_equal_weight_curve() -> None:
    curve = np.array([100.0, 120.0, 60.0, 90.0])
    assert np.isclose(_max_drawdown(curve), 0.5)  # 120 -> 60
    bench = _equal_weight_curve(np.array([0.1, -0.5, 0.5]))
    np.testing.assert_allclose(bench[0], 100.0)
    np.testing.assert_allclose(bench[-1], 100.0 * 1.1 * 0.5 * 1.5)
