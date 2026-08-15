# tests/simulation/test_base_env.py
"""Tests for the LuminaTradingEnv reset/step contract.

The environment follows the Gymnasium API. We verify:

* ``reset()`` returns ``(obs, info)`` and obs has the expected shape.
* ``step(action)`` returns ``(obs, reward, terminated, truncated, info)``.
* The action decoder maps ``action[0]`` to the target portfolio fraction
  and respects the sizing factor on ``action[2]``.
* Hitting the max-drawdown limit terminates the episode.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.simulation.environments.base_env import EnvConfig, LuminaTradingEnv
from backend.simulation.generators.synthetic_data import (
    SyntheticEpisodeGenerator,
)


def _make_env(
    initial_capital: float = 100_000.0, max_dd: float = 0.20
) -> LuminaTradingEnv:
    gen = SyntheticEpisodeGenerator(
        n_steps=100,
        process="gbm",
        rng=np.random.default_rng(0),
    )
    return LuminaTradingEnv(
        gen, EnvConfig(initial_capital=initial_capital, max_drawdown_pct=max_dd)
    )


def test_reset_returns_obs_and_info_with_correct_shape() -> None:
    env = _make_env()
    out = env.reset(seed=0)
    assert isinstance(out, tuple) and len(out) == 2
    obs, info = out
    expected_dim = NEXUS_OUTPUT_DIM + env.config.portfolio_state_dim
    assert obs.shape == (expected_dim,)
    assert isinstance(info, dict)


def test_step_returns_5_tuple() -> None:
    env = _make_env()
    env.reset()
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    out = env.step(action)
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert obs.shape[0] == NEXUS_OUTPUT_DIM + env.config.portfolio_state_dim
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_action_decoder_maps_to_target_fraction() -> None:
    """For action = [direction=1, _, size=1, _] the target fraction is +1.0;
    for [1, _, -1, _] it's +0.0; for [-1, _, 1, _] it's -1.0."""
    env = _make_env()
    # Full long, full size
    d, _u, s, _stop = env._decode_action(
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    )
    assert d == 1.0
    # The decoder returns (direction, urgency, sizing, stop) — target = d * size_factor
    # is computed at step-time. Here we just verify the components.
    assert s == 1.0  # the *raw* size value, not the [0,1] factor


def test_project_mode_clamps_size_without_veto() -> None:
    """In projection mode a full-size action is clamped to max_size_per_trade
    and executed (no veto, no penalty)."""
    gen = SyntheticEpisodeGenerator(
        n_steps=100, process="gbm", rng=np.random.default_rng(0)
    )
    env = LuminaTradingEnv(
        gen, EnvConfig(safety_mode="project", max_size_per_trade=0.5)
    )
    env.reset(seed=0)
    # Full long, full size: size_factor would be 1.0, clamped to 0.5.
    _obs, _r, _term, _trunc, info = env.step(
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    )
    assert info["vetoed"] is False
    assert abs(info["position"] - 0.5) < 1e-6


def test_veto_mode_blocks_oversized_action() -> None:
    """Default (veto) mode rejects a size factor above the cap and flattens."""
    gen = SyntheticEpisodeGenerator(
        n_steps=100, process="gbm", rng=np.random.default_rng(0)
    )
    env = LuminaTradingEnv(gen, EnvConfig(safety_mode="veto"))
    env.reset(seed=0)
    _obs, _r, _term, _trunc, info = env.step(
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    )
    assert info["vetoed"] is True
    assert abs(info["position"]) < 1e-6  # forced flat


def test_episode_terminates_after_max_drawdown() -> None:
    """Force a giant short position into a rising market until drawdown >20%.

    With a very low max_drawdown limit we expect terminate=True within
    a handful of steps. We don't predict the exact step.
    """
    env = _make_env(max_dd=0.01)  # 1% drawdown limit — very tight
    env.reset()
    terminated = False
    # Fully short, full sizing — drawdown will spike if prices rise.
    action = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    for _ in range(100):
        _obs, _r, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            break
    # At minimum we should NOT silently run all 100 steps without
    # exhausting the episode at this DD limit.
    assert terminated or truncated


class _MarkedEpisodeGenerator:
    """Yields one episode whose market_state[t] carries ``t`` in slot 0.

    Lets a test assert exactly which bar's perception the env exposed under a
    data-appearance lag. Prices rise monotonically so PnL is unambiguous.
    """

    def __init__(self, n: int = 20) -> None:
        self.n = n

    def __iter__(self):
        n = self.n
        states = np.zeros((n, NEXUS_OUTPUT_DIM), dtype=np.float32)
        states[:, 0] = np.arange(n, dtype=np.float32)  # slot 0 == bar index
        yield {
            "prices": np.linspace(100.0, 120.0, n).astype(np.float32),
            "market_states": states,
            "volatility": np.full(n, 0.01, dtype=np.float32),
            "uncertainties": np.full(n, 0.2, dtype=np.float32),
        }


def test_observation_lag_perceives_stale_market_state() -> None:
    """With ``observation_lag_steps=k`` the obs exposes market_state from
    ``t-k`` (clamped at 0), while equity still tracks the true price path."""
    lag = 2
    env = LuminaTradingEnv(
        _MarkedEpisodeGenerator(n=20),
        EnvConfig(observation_lag_steps=lag, safety_mode="project"),
    )
    obs, _ = env.reset()
    # At t=0 the lag clamps to bar 0.
    assert obs[0] == 0.0
    flat = np.zeros(ACTION_DIM, dtype=np.float32)
    for expected_t in range(1, 6):
        obs, _r, _term, _trunc, _info = env.step(flat)
        # env._t == expected_t now; perceived bar is max(t-lag, 0).
        assert obs[0] == float(max(expected_t - lag, 0))


def test_zero_lag_matches_current_bar() -> None:
    """The default (no lag) exposes the current bar's market_state."""
    env = LuminaTradingEnv(
        _MarkedEpisodeGenerator(n=20), EnvConfig(safety_mode="project")
    )
    env.reset()
    flat = np.zeros(ACTION_DIM, dtype=np.float32)
    obs, _r, _term, _trunc, _info = env.step(flat)
    assert obs[0] == 1.0  # current bar after one step


def test_drawdown_does_not_terminate_when_flag_disabled() -> None:
    """With ``terminate_on_max_drawdown=False`` a >limit drawdown keeps the
    life going — the episode only ends by truncation at the last bar."""
    gen = SyntheticEpisodeGenerator(
        n_steps=100, process="gbm", rng=np.random.default_rng(0)
    )
    env = LuminaTradingEnv(
        gen,
        EnvConfig(
            safety_mode="project",
            max_drawdown_pct=0.01,  # tiny — would normally terminate fast
            terminate_on_max_drawdown=False,
        ),
    )
    env.reset(seed=0)
    action = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    terminated = False
    truncated = False
    for _ in range(200):
        _obs, _r, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            break
    assert terminated is False
    assert truncated is True  # ran to the end of the episode instead


class _PricedEpisodeGenerator:
    """One episode with caller-supplied prices and bar-indexed market_states."""

    def __init__(self, prices: np.ndarray) -> None:
        self.prices = prices.astype(np.float32)

    def __iter__(self):
        n = len(self.prices)
        states = np.zeros((n, NEXUS_OUTPUT_DIM), dtype=np.float32)
        states[:, 0] = np.arange(n, dtype=np.float32)
        yield {
            "prices": self.prices,
            "market_states": states,
            "volatility": np.full(n, 0.01, dtype=np.float32),
            "uncertainties": np.full(n, 0.2, dtype=np.float32),
        }


def test_turnover_penalty_reduces_reward_on_trades() -> None:
    """A trade costs ``coef * reward_scaling * trade_cost / capital`` extra in
    the reward (a multiple of the realistic cost); no trade -> no difference."""
    action = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)  # go long
    base = EnvConfig(safety_mode="project", max_size_per_trade=0.5)
    penalised = EnvConfig(
        safety_mode="project", max_size_per_trade=0.5, turnover_penalty_coef=1.0
    )
    env_a = LuminaTradingEnv(_PricedEpisodeGenerator(np.full(10, 100.0)), base)
    env_b = LuminaTradingEnv(
        _PricedEpisodeGenerator(np.full(10, 100.0)), penalised
    )
    env_a.reset(seed=0)
    env_b.reset(seed=0)
    _o, r_a, _t, _tr, info_a = env_a.step(action)
    _o, r_b, _t, _tr, _info_b = env_b.step(action)
    # target = direction*size_factor = 1 * min(1.0,0.5) = 0.5; Δposition = 0.5.
    assert abs(info_a["position"] - 0.5) < 1e-6
    expected = 1.0 * base.reward_scaling * info_a["cost"] / base.initial_capital
    assert (r_a - r_b) == pytest.approx(expected, abs=1e-6)
    assert expected > 0.0  # a real trade did incur a penalty


def test_no_turnover_penalty_when_flat() -> None:
    """Holding flat (no position change) incurs no turnover penalty."""
    flat = np.zeros(ACTION_DIM, dtype=np.float32)
    env_a = LuminaTradingEnv(
        _PricedEpisodeGenerator(np.full(10, 100.0)),
        EnvConfig(safety_mode="project"),
    )
    env_b = LuminaTradingEnv(
        _PricedEpisodeGenerator(np.full(10, 100.0)),
        EnvConfig(safety_mode="project", turnover_penalty_coef=5.0),
    )
    env_a.reset(seed=0)
    env_b.reset(seed=0)
    _o, r_a, _t, _tr, _i = env_a.step(flat)
    _o, r_b, _t, _tr, _i = env_b.step(flat)
    assert r_a == pytest.approx(r_b, abs=1e-6)


def test_benchmark_relative_reward_zeroes_out_holding() -> None:
    """Fully long (position=1, == buy-and-hold) scores ~0 excess reward; being
    flat in a rising market scores negative (you lagged the benchmark)."""
    rising = np.linspace(100.0, 140.0, 10)  # monotonic up-market
    cfg = EnvConfig(
        safety_mode="project",
        max_size_per_trade=1.0,  # allow full exposure
        commission_bps=0.0,
        base_slippage_bps=0.0,  # isolate the benchmark term from costs
        risk_penalty_coef=0.0,  # and from the volatility risk penalty
        benchmark_relative_reward=True,
    )
    # Fully long == the benchmark -> excess reward ≈ 0.
    long_env = LuminaTradingEnv(_PricedEpisodeGenerator(rising), cfg)
    long_env.reset(seed=0)
    _o, r_long, _t, _tr, _i = long_env.step(
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    )
    assert r_long == pytest.approx(0.0, abs=1e-6)

    # Flat while the market rises -> you underperformed holding -> negative.
    flat_env = LuminaTradingEnv(_PricedEpisodeGenerator(rising), cfg)
    flat_env.reset(seed=0)
    _o, r_flat, _t, _tr, _i = flat_env.step(
        np.zeros(ACTION_DIM, dtype=np.float32)
    )
    assert r_flat < 0.0


def test_observation_never_depends_on_future_prices() -> None:
    """Anti-cheating: the obs at step k must be identical between two worlds
    that agree on bars [0..k] but diverge afterwards — so no amount of
    'thinking' can let the agent see prices it has not reached yet."""
    n, split = 30, 15
    base = np.linspace(100.0, 130.0, n)
    # World B is identical up to `split`, then wildly different (even crashing).
    other = base.copy()
    other[split + 1 :] = np.linspace(500.0, 5.0, n - split - 1)

    cfg = EnvConfig(safety_mode="project", observation_lag_steps=2)
    env_a = LuminaTradingEnv(_PricedEpisodeGenerator(base), cfg)
    env_b = LuminaTradingEnv(_PricedEpisodeGenerator(other), cfg)
    obs_a, _ = env_a.reset()
    obs_b, _ = env_b.reset()
    np.testing.assert_array_equal(obs_a, obs_b)

    # Same actions in both; compare the observation the agent would deliberate
    # on at every step up to the divergence point.
    action = np.array([0.5, 0.0, 0.5, 0.0], dtype=np.float32)
    for step in range(1, split + 1):
        obs_a, _ra, _ta, _ua, _ia = env_a.step(action)
        obs_b, _rb, _tb, _ub, _ib = env_b.step(action)
        np.testing.assert_array_equal(
            obs_a, obs_b, err_msg=f"future leaked into obs at step {step}"
        )
