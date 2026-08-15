# tests/simulation/test_portfolio_env.py
"""Tests for the multi-asset PortfolioTradingEnv."""

from __future__ import annotations

import numpy as np

from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.simulation.environments.portfolio_env import (
    PortfolioEnvConfig,
    PortfolioTradingEnv,
    _DifferentialSharpe,
)


def _episode(prices: np.ndarray) -> dict:
    n, t = prices.shape
    return {
        "prices": prices.astype(np.float32),
        "market_states": np.zeros((n, t, NEXUS_OUTPUT_DIM), dtype=np.float32),
        "volatility": np.full((n, t), 0.01, dtype=np.float32),
        "tickers": [f"A{i}" for i in range(n)],
        "timestamps": np.arange(t).astype("datetime64[D]"),
    }


class _OneShot:
    def __init__(self, ep: dict) -> None:
        self.ep = ep

    def __iter__(self):
        yield self.ep


def _concentrate_on(asset: int, n: int) -> np.ndarray:
    """Action that wants full exposure to one asset, none to the rest."""
    a = np.full((n, ACTION_DIM), -1.0, dtype=np.float32)  # size_factor -> 0
    a[:, 0] = 0.0  # direction 0 everywhere
    a[asset, 0] = 1.0  # full long on the chosen asset
    a[asset, 2] = 1.0  # full size on it
    return a


def _env(prices: np.ndarray, **cfg) -> PortfolioTradingEnv:
    return PortfolioTradingEnv(
        _OneShot(_episode(prices)), PortfolioEnvConfig(**cfg)
    )


def test_obs_and_action_shapes() -> None:
    prices = np.array([[100.0, 110.0], [100.0, 100.0], [100.0, 90.0]])
    env = _env(prices)
    obs, _ = env.reset()
    assert obs.shape == (3, NEXUS_OUTPUT_DIM + 4)
    _o, reward, _t, _tr, info = env.step(_concentrate_on(0, 3))
    assert reward.shape == (3,)  # shared reward, one row per asset
    assert "weights" in info and info["weights"].shape == (3,)


def test_budget_never_leverages() -> None:
    """Even with everyone screaming 'max long', total weight ≤ 1."""
    prices = np.full((4, 2), 100.0)
    prices[:, 1] = 105.0
    env = _env(prices)
    env.reset()
    full = np.ones((4, ACTION_DIM), dtype=np.float32)  # all max long
    _o, _r, _t, _tr, info = env.step(full)
    assert info["weights"].sum() <= 1.0 + 1e-6


def test_beats_equal_weight_by_concentrating_on_winner() -> None:
    """Putting all weight on the +10% asset beats equal-weight (excess > 0)."""
    prices = np.array([[100.0, 110.0], [100.0, 100.0], [100.0, 90.0]])
    env = _env(prices, benchmark_relative_reward=True)
    env.reset()
    _o, reward, _t, _tr, info = env.step(_concentrate_on(0, 3))
    assert info["portfolio_return"] > info["benchmark_return"]
    assert info["excess_return"] > 0.0
    assert reward[0] > 0.0


def test_softmax_never_collapses_to_cash() -> None:
    """The cash-collapse guard: even all-bearish actions stay fully invested.

    Under the default softmax allocation there is no all-cash basin — every
    action maps to a fully-invested simplex, so ``Σ wᵢ == 1`` and no row is
    starved to exactly zero. (Under the legacy budget decode this same action
    would yield all-cash, which is the trap PPO got stuck in.)
    """
    prices = np.full((4, 2), 100.0)
    prices[:, 1] = 105.0
    env = _env(prices)  # allocation defaults to "softmax"
    env.reset()
    all_bearish = np.full((4, ACTION_DIM), -1.0, dtype=np.float32)
    _o, _r, _t, _tr, info = env.step(all_bearish)
    np.testing.assert_allclose(info["weights"].sum(), 1.0, atol=1e-6)
    assert info["cash_weight"] < 1e-6
    assert np.all(info["weights"] > 0.0)


def test_softmax_zero_signal_is_equal_weight() -> None:
    """A zero-signal action lands exactly on equal-weight (the benchmark)."""
    prices = np.array([[100.0, 110.0], [100.0, 100.0], [100.0, 90.0]])
    env = _env(prices, benchmark_relative_reward=True)
    env.reset()
    neutral = np.zeros((3, ACTION_DIM), dtype=np.float32)  # score == 0 each
    _o, _r, _t, _tr, info = env.step(neutral)
    np.testing.assert_allclose(
        info["weights"], [1 / 3, 1 / 3, 1 / 3], atol=1e-6
    )
    assert abs(info["excess_return"]) < 1e-9


def test_legacy_budget_mode_can_hold_cash() -> None:
    """The opt-in legacy decode still parks in cash on all-bearish actions."""
    prices = np.full((3, 2), 100.0)
    prices[:, 1] = 105.0
    env = _env(prices, allocation="budget")
    env.reset()
    all_bearish = np.full((3, ACTION_DIM), -1.0, dtype=np.float32)
    _o, _r, _t, _tr, info = env.step(all_bearish)
    np.testing.assert_allclose(info["weights"].sum(), 0.0, atol=1e-6)
    np.testing.assert_allclose(info["cash_weight"], 1.0, atol=1e-6)


def test_differential_sharpe_warmup_is_zero() -> None:
    """During warm-up the DSR emits exactly 0 (no early-life blow-up)."""
    dsr = _DifferentialSharpe(eta=0.01, warmup=5)
    rng = np.random.default_rng(0)
    warm = [dsr.update(float(r)) for r in rng.normal(0, 0.01, size=5)]
    assert all(d == 0.0 for d in warm)


def test_differential_sharpe_prefers_low_variance() -> None:
    """For equal mean return, a steadier stream earns a higher Sharpe sum."""

    def _cum(returns: list[float]) -> float:
        dsr = _DifferentialSharpe(eta=0.05, warmup=3)
        return sum(dsr.update(r) for r in returns)

    steady = [0.01] * 60
    choppy = [0.06 if i % 2 else -0.04 for i in range(60)]  # same 0.01 mean
    assert np.isclose(np.mean(steady), np.mean(choppy))
    assert _cum(steady) > _cum(choppy)


def test_differential_sharpe_reward_mode_runs() -> None:
    """The env wires the DSR reward without shape/contract regressions."""
    prices = np.array([[100.0, 110.0], [100.0, 105.0], [100.0, 100.0]])
    env = _env(prices, reward_mode="differential_sharpe", sharpe_warmup=0)
    env.reset()
    _o, reward, _t, _tr, info = env.step(np.ones((3, ACTION_DIM), np.float32))
    assert reward.shape == (3,)
    assert np.all(reward == reward[0])  # shared across asset-rows
    assert "excess_return" in info


def test_equal_weight_scores_zero_excess() -> None:
    """Matching naive equal-weight diversification gives ~0 excess reward."""
    prices = np.array([[100.0, 110.0], [100.0, 100.0], [100.0, 90.0]])
    env = _env(
        prices, benchmark_relative_reward=True, turnover_penalty_coef=0.0
    )
    env.reset()
    equal = np.ones(
        (3, ACTION_DIM), dtype=np.float32
    )  # equal desired -> 1/3 each
    _o, reward, _t, _tr, info = env.step(equal)
    np.testing.assert_allclose(
        info["weights"], [1 / 3, 1 / 3, 1 / 3], atol=1e-6
    )
    assert abs(info["excess_return"]) < 1e-9
    assert abs(float(reward[0])) < 1e-6
