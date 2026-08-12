# tests/cognition/test_ppo_agent.py
"""Tests for the PPO agent's buffer + act() shape contract.

Full PPO training is too heavy to exercise in a unit test (we'd need a
real env). What we pin instead is the shape and reproducibility of the
public surface — exactly what production code consumes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent, PPOConfig, RolloutBuffer
from backend.cognition.agent.uncertainty_gate import (
    UncertaintyGate,
    UncertaintyGateConfig,
)
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


@pytest.fixture
def agent() -> PPOAgent:
    torch.manual_seed(0)
    policy = PolicyNetwork(state_dim=_STATE_DIM)
    gate = UncertaintyGate(
        UncertaintyGateConfig(warmup_steps=0, rolling_window=3)
    )
    return PPOAgent(policy, gate, PPOConfig(), device="cpu")


def test_act_returns_five_tuple_with_correct_shapes(agent: PPOAgent) -> None:
    """act(state) → (action, log_prob, value, uncertainty, vetoed)."""
    state = np.random.randn(_STATE_DIM).astype(np.float32)
    out = agent.act(state)
    assert len(out) == 5
    action, log_prob, value, uncertainty, vetoed = out
    assert isinstance(action, np.ndarray)
    assert action.shape == (ACTION_DIM,)
    assert isinstance(log_prob, float)
    assert isinstance(value, float)
    assert 0.0 <= float(uncertainty) <= 1.5
    assert isinstance(vetoed, bool)


def test_act_deterministic_is_reproducible(agent: PPOAgent) -> None:
    """Two consecutive deterministic acts on the same state must agree.

    ``act`` runs MC-Dropout *regardless* of deterministic mode (the flag
    only controls whether we sample or use the mean of the resulting
    samples). For true reproducibility we explicitly put the policy in
    eval() so dropout is disabled.
    """
    state = np.zeros(_STATE_DIM, dtype=np.float32)
    agent.policy.eval()
    a1, _, _, _, _ = agent.act(state, deterministic=True)
    a2, _, _, _, _ = agent.act(state, deterministic=True)
    agent.policy.train()
    np.testing.assert_allclose(a1, a2)


def test_deliberate_returns_same_contract_as_act(agent: PPOAgent) -> None:
    """deliberate(state, budget) → (action, log_prob, value, uncertainty, vetoed)."""
    state = np.random.randn(_STATE_DIM).astype(np.float32)
    out = agent.deliberate(state, budget_ms=50.0)
    assert len(out) == 5
    action, log_prob, value, uncertainty, vetoed = out
    assert action.shape == (ACTION_DIM,)
    assert isinstance(log_prob, float)
    assert isinstance(value, float)
    assert 0.0 <= float(uncertainty) <= 1.5
    assert isinstance(vetoed, bool)


def test_deliberate_zero_budget_falls_back_to_act(agent: PPOAgent) -> None:
    """A non-positive budget must behave exactly like a single act()."""
    state = np.zeros(_STATE_DIM, dtype=np.float32)
    agent.policy.eval()  # disable dropout for determinism
    a_act, _, _, _, _ = agent.act(state, deterministic=True)
    a_delib, _, _, _, _ = agent.deliberate(
        state, budget_ms=0.0, deterministic=True
    )
    agent.policy.train()
    np.testing.assert_allclose(a_act, a_delib)


def test_deliberate_pools_more_samples_with_larger_budget(
    agent: PPOAgent,
) -> None:
    """A longer budget should gather at least as many MC rounds (no error,
    one gate consultation) — we assert it runs and stays in range."""
    state = np.random.randn(_STATE_DIM).astype(np.float32)
    a, _lp, _v, unc, _vetoed = agent.deliberate(state, budget_ms=30.0)
    assert 0.0 <= float(unc) <= 1.5
    # The attention-refined committed action stays in the valid range.
    assert np.all(np.isfinite(a))
    assert a.shape == (ACTION_DIM,)


def test_attention_pool_is_convex_combination() -> None:
    """The self-attention pool over candidate decisions is a softmax-weighted
    sum, so each committed component stays within the candidates' range."""
    candidates = np.array(
        [[1.0, 0.5, -0.2, 0.0], [-1.0, 0.0, 0.3, 0.1], [0.2, -0.4, 0.0, -0.5]],
        dtype=np.float32,
    )
    values = np.array([0.1, 0.2, 0.0], dtype=np.float32)
    query = np.zeros(4, dtype=np.float32)
    pooled = PPOAgent._attention_pool(
        candidates, values, query, temperature=1.0
    )
    assert np.all(pooled >= candidates.min(axis=0) - 1e-6)
    assert np.all(pooled <= candidates.max(axis=0) + 1e-6)


def test_attention_pool_favours_higher_value_candidate() -> None:
    """A candidate the critic rates far higher should dominate the weighted
    decision — the agent attends to its more promising own proposals."""
    candidates = np.array(
        [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    values = np.array([10.0, 0.0], dtype=np.float32)  # first is far better
    query = np.zeros(4, dtype=np.float32)
    pooled = PPOAgent._attention_pool(
        candidates, values, query, temperature=5.0
    )
    np.testing.assert_allclose(pooled, candidates[0], atol=1e-2)


def test_uncertainty_excludes_action_distribution_noise() -> None:
    """A stochastic policy with no dropout has zero epistemic uncertainty."""
    torch.manual_seed(11)
    policy = PolicyNetwork(
        state_dim=_STATE_DIM,
        actor_dropout=0.0,
        critic_dropout=0.0,
    )
    gate = UncertaintyGate(
        UncertaintyGateConfig(warmup_steps=0, rolling_window=3)
    )
    zero_dropout_agent = PPOAgent(
        policy,
        gate,
        PPOConfig(),
        device="cpu",
        mc_samples=8,
    )
    state = np.zeros(_STATE_DIM, dtype=np.float32)
    _action, _log_prob, _value, uncertainty, vetoed = zero_dropout_agent.act(
        state, apply_gate=False
    )
    assert uncertainty == pytest.approx(0.0, abs=1e-8)
    assert vetoed is False
    assert len(gate._history) == 0


def test_returned_log_probability_matches_returned_action() -> None:
    """PPO must store the density of the exact action sent to the environment."""
    torch.manual_seed(12)
    policy = PolicyNetwork(
        state_dim=_STATE_DIM,
        actor_dropout=0.0,
        critic_dropout=0.0,
    )
    gate = UncertaintyGate(
        UncertaintyGateConfig(warmup_steps=0, rolling_window=3)
    )
    exact_agent = PPOAgent(policy, gate, device="cpu", mc_samples=3)
    state = np.linspace(-1.0, 1.0, _STATE_DIM, dtype=np.float32)
    action, old_log_prob, _value, _uncertainty, _vetoed = exact_agent.act(
        state, apply_gate=False
    )
    state_t = torch.from_numpy(state).unsqueeze(0)
    action_t = torch.from_numpy(action).unsqueeze(0)
    with torch.no_grad():
        evaluated, _entropy, _value_t = policy.evaluate_actions(
            state_t, action_t
        )
    assert old_log_prob == pytest.approx(float(evaluated.item()), abs=2e-5)


def test_vectorized_gae_matches_single_trajectory(agent: PPOAgent) -> None:
    """For N=1 the per-env vectorized GAE must equal the trusted single-env
    ``compute_gae`` over the same trajectory (same math, different layout)."""
    rng = np.random.default_rng(1)
    t_steps = 12
    rewards = rng.standard_normal(t_steps).astype(np.float32)
    values = rng.standard_normal(t_steps).astype(np.float32)
    dones = np.zeros(t_steps, dtype=np.float32)
    dones[5] = 1.0  # an episode boundary mid-buffer
    last_value = 0.37

    # Single-env path via the rollout buffer.
    agent.buffer.clear()
    for t in range(t_steps):
        agent.buffer.add(
            state=np.zeros(_STATE_DIM, dtype=np.float32),
            action=np.zeros(ACTION_DIM, dtype=np.float32),
            log_prob=0.0,
            value=float(values[t]),
            reward=float(rewards[t]),
            done=bool(dones[t]),
            uncertainty=0.0,
        )
    adv_single, ret_single = agent.compute_gae(last_value)

    # Vectorized path with N=1.
    adv_vec, ret_vec = agent._compute_gae_vec(
        rewards[:, None],
        values[:, None],
        dones[:, None],
        np.array([last_value]),
    )
    np.testing.assert_allclose(adv_vec[:, 0], adv_single, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ret_vec[:, 0], ret_single, rtol=1e-5, atol=1e-6)
    agent.buffer.clear()


def test_update_from_rollout_runs_and_returns_metrics(agent: PPOAgent) -> None:
    """A (T, N) rollout produces a real PPO update (not skipped)."""
    t_steps, n_envs = 8, 8  # T*N = 64 == default batch_size
    rng = np.random.default_rng(2)
    states = rng.standard_normal((t_steps, n_envs, _STATE_DIM)).astype(
        np.float32
    )
    actions = rng.uniform(-1, 1, (t_steps, n_envs, ACTION_DIM)).astype(
        np.float32
    )
    log_probs = rng.standard_normal((t_steps, n_envs)).astype(np.float32)
    values = rng.standard_normal((t_steps, n_envs)).astype(np.float32)
    rewards = rng.standard_normal((t_steps, n_envs)).astype(np.float32)
    dones = np.zeros((t_steps, n_envs), dtype=np.float32)
    last_values = rng.standard_normal(n_envs).astype(np.float32)

    metrics = agent.update_from_rollout(
        states, actions, log_probs, values, rewards, dones, last_values
    )
    assert "skipped" not in metrics
    assert metrics["n_updates"] > 0
    assert np.isfinite(metrics["policy_loss"])


def test_value_batch_shape_and_no_gate_side_effects(agent: PPOAgent) -> None:
    """value_batch returns one value per state and does not advance the gate."""
    states = np.random.randn(5, _STATE_DIM).astype(np.float32)
    before = len(agent.gate._history)  # gate must be untouched
    values = agent.value_batch(states)
    assert values.shape == (5,)
    assert len(agent.gate._history) == before


def test_rollout_buffer_accumulates_and_clears() -> None:
    buf = RolloutBuffer()
    assert len(buf) == 0
    buf.add(
        state=np.zeros(_STATE_DIM, dtype=np.float32),
        action=np.zeros(ACTION_DIM, dtype=np.float32),
        log_prob=-1.0,
        value=0.5,
        reward=0.1,
        done=False,
        uncertainty=0.2,
    )
    assert len(buf) == 1
    buf.clear()
    assert len(buf) == 0


def test_compute_gae_matches_simple_case(agent: PPOAgent) -> None:
    """Single-step terminal rollout: advantage = reward - value."""
    agent.buffer.clear()
    agent.buffer.add(
        state=np.zeros(_STATE_DIM, dtype=np.float32),
        action=np.zeros(ACTION_DIM, dtype=np.float32),
        log_prob=-1.0,
        value=0.5,
        reward=1.0,
        done=True,
        uncertainty=0.1,
    )
    adv, _returns = agent.compute_gae(last_value=0.0)
    assert adv.shape == (1,)
    assert pytest.approx(adv[0], rel=1e-5) == 0.5
