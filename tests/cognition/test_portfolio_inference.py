# tests/cognition/test_portfolio_inference.py
"""PortfolioAllocator serving inference + train/serve decode parity."""

from __future__ import annotations

import numpy as np
import pytest

from backend.cognition.agent.portfolio_inference import PortfolioAllocator
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.simulation.environments.portfolio_env import (
    PortfolioEnvConfig,
    PortfolioTradingEnv,
    decode_portfolio_weights,
)

_TICKERS = ["A", "B", "C"]


def _allocator() -> PortfolioAllocator:
    # Random weights require a deliberate smoke-test opt-in.
    return PortfolioAllocator(
        "models/agent/does_not_exist.pt", _TICKERS, allow_random=True
    )


def test_missing_checkpoint_fails_closed() -> None:
    with pytest.raises(FileNotFoundError, match="Portfolio checkpoint missing"):
        PortfolioAllocator("models/agent/does_not_exist.pt", _TICKERS)


def test_decode_matches_env_target_weights() -> None:
    """The shared decode is byte-identical to what the env uses internally."""
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, size=(3, ACTION_DIM)).astype(np.float32)
    env = PortfolioTradingEnv.__new__(PortfolioTradingEnv)
    env.config = PortfolioEnvConfig()
    np.testing.assert_array_equal(
        env._target_weights(actions),
        decode_portfolio_weights(
            actions,
            allocation=env.config.allocation,
            softmax_temperature=env.config.softmax_temperature,
            long_only=env.config.long_only,
        ),
    )


def test_allocator_outputs_valid_simplex() -> None:
    alloc = _allocator()
    ms = np.zeros((3, NEXUS_OUTPUT_DIM), dtype=np.float32)
    out = alloc.allocate(ms)
    w = np.array(list(out["weights"].values()))
    assert set(out["weights"]) == set(_TICKERS)
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-6)  # softmax => invested
    assert np.all(w >= 0.0)


def test_allocator_is_deterministic() -> None:
    alloc = _allocator()
    ms = np.linspace(-1, 1, 3 * NEXUS_OUTPUT_DIM, dtype=np.float32).reshape(
        3, NEXUS_OUTPUT_DIM
    )
    first = alloc.allocate(ms)["weights"]
    second = alloc.allocate(ms)["weights"]
    assert first == second


def test_trades_are_target_minus_current() -> None:
    alloc = _allocator()
    ms = np.zeros((3, NEXUS_OUTPUT_DIM), dtype=np.float32)
    current = np.array([0.5, 0.3, 0.2])
    out = alloc.allocate(ms, current_weights=current)
    for i, t in enumerate(_TICKERS):
        assert np.isclose(
            out["trades"][t], out["weights"][t] - current[i], atol=1e-6
        )


def test_rejects_wrong_state_shape() -> None:
    alloc = _allocator()
    try:
        alloc.allocate(np.zeros((2, NEXUS_OUTPUT_DIM), dtype=np.float32))
    except ValueError as e:
        assert "market_states must be" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError on mismatched shape")
