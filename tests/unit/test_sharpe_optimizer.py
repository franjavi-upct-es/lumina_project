"""Unit tests for Spartan Phase C (Sharpe optimizer).

These pin the invariants that the production-served checkpoint depends on:

* the *best* evaluated policy is restored into the agent before returning
  (so ``final.pt`` == ``best_sharpe.pt``), and
* evaluation is reproducible (fixed-seed), so checkpoints are comparable
  and early-stopping is meaningful.

A regression here previously shipped the *last* (degraded) policy as the
production model.
"""

from __future__ import annotations

import torch

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent, PPOConfig
from backend.cognition.agent.uncertainty_gate import (
    UncertaintyGate,
    UncertaintyGateConfig,
)
from backend.cognition.training.sharpe_optimizer import (
    SharpeOptimizer,
    SharpeOptimizerConfig,
)
from backend.config.constants import NEXUS_OUTPUT_DIM
from backend.simulation.environments.base_env import EnvConfig, LuminaTradingEnv
from backend.simulation.generators.synthetic_data import (
    SyntheticEpisodeGenerator,
)

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


def _make_agent_and_env(n_steps: int = 16):
    policy = PolicyNetwork(state_dim=_STATE_DIM, distribution="gaussian")
    gate = UncertaintyGate(UncertaintyGateConfig())
    agent = PPOAgent(policy, gate, PPOConfig(), device="cpu")
    clean_gen = SyntheticEpisodeGenerator(
        n_steps=n_steps, process="jump_diffusion"
    )
    env = LuminaTradingEnv(clean_gen, EnvConfig())
    return agent, env, clean_gen


def _state_dicts_equal(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]
) -> bool:
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def test_eval_is_seed_reproducible():
    """Two evaluations of the same policy must score identically."""
    agent, env, clean_gen = _make_agent_and_env()
    opt = SharpeOptimizer(
        env, clean_gen, SharpeOptimizerConfig(eval_episodes=3)
    )

    first = opt._evaluate(agent)
    second = opt._evaluate(agent)

    assert first == second


def test_restore_best_and_early_stop(tmp_path, monkeypatch):
    """The best (not last) policy is restored, persisted, and early stop fires."""
    agent, env, clean_gen = _make_agent_and_env()
    cfg = SharpeOptimizerConfig(
        eval_every_n_episodes=1,
        smoothing_window=1,
        improvement_margin=0.0,
        patience=2,
        min_episodes=1,
        checkpoint_path=tmp_path / "best_sharpe.pt",
    )
    opt = SharpeOptimizer(env, clean_gen, cfg)

    # Scripted OOS curve: rises to a peak at episode 2, then decays. The
    # optimizer should lock in the episode-2 policy and stop after `patience`
    # non-improving evals.
    scripted = iter([1.0, 5.0, 3.0, 2.0, 2.0, 2.0])

    def fake_eval(_agent):
        value = next(scripted, 2.0)
        return value, value / 313.0

    monkeypatch.setattr(opt, "_evaluate", fake_eval)

    metrics = opt.run(agent, episodes=10)

    assert metrics["early_stopped"] == 1.0
    assert metrics["best_oos"] == 5.0
    assert metrics["n_episodes_run"] < 10  # stopped early
    # The restore invariant: the agent now holds exactly the persisted best.
    assert cfg.checkpoint_path.is_file()
    saved = torch.load(
        cfg.checkpoint_path, map_location="cpu", weights_only=True
    )
    assert _state_dicts_equal(saved, agent.policy.state_dict())


def test_no_eval_fallback_serves_last_policy(tmp_path):
    """With fewer episodes than the eval cadence, fall back to the last policy."""
    agent, env, clean_gen = _make_agent_and_env()
    cfg = SharpeOptimizerConfig(
        eval_every_n_episodes=50,  # never reached
        checkpoint_path=tmp_path / "best_sharpe.pt",
        eval_episodes=2,
    )
    opt = SharpeOptimizer(env, clean_gen, cfg)

    metrics = opt.run(agent, episodes=1)

    assert metrics["early_stopped"] == 0.0
    assert metrics["served_oos"] == metrics["best_oos"]
    # Fallback still persists a checkpoint equal to the served policy.
    assert cfg.checkpoint_path.is_file()
    saved = torch.load(
        cfg.checkpoint_path, map_location="cpu", weights_only=True
    )
    assert _state_dicts_equal(saved, agent.policy.state_dict())


def test_target_kl_is_restored_after_run(tmp_path):
    """Phase C tightens target_kl transiently but must not leak the change."""
    agent, env, clean_gen = _make_agent_and_env()
    original_kl = agent.config.target_kl
    cfg = SharpeOptimizerConfig(
        eval_every_n_episodes=50,
        target_kl=0.05,
        checkpoint_path=tmp_path / "best_sharpe.pt",
        eval_episodes=2,
    )
    opt = SharpeOptimizer(env, clean_gen, cfg)

    opt.run(agent, episodes=1)

    assert agent.config.target_kl == original_kl


def test_vectorized_run_restores_best_and_early_stops(tmp_path, monkeypatch):
    """The vectorized Phase C honours the same best-restore + early-stop
    invariants as the single-env path, via the shared selection/_finalize."""
    agent, env, clean_gen = _make_agent_and_env(n_steps=20)
    cfg = SharpeOptimizerConfig(
        num_envs=4,
        update_every_n_steps=40,
        eval_every_n_episodes=4,
        smoothing_window=1,
        improvement_margin=0.0,
        patience=2,
        min_episodes=4,
        eval_episodes=2,
        checkpoint_path=tmp_path / "best_sharpe.pt",
    )

    def factory() -> LuminaTradingEnv:
        return LuminaTradingEnv(clean_gen, EnvConfig(safety_mode="project"))

    opt = SharpeOptimizer(env, clean_gen, cfg, env_factory=factory)

    # Peak at the second eval, then decay → best is locked at 5.0, early stop.
    scripted = iter([1.0, 5.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0])

    def fake_eval(_agent):
        value = next(scripted, 2.0)
        return value, value / 313.0

    monkeypatch.setattr(opt, "_evaluate", fake_eval)

    metrics = opt.run(agent, episodes=200)

    assert metrics["best_oos"] == 5.0
    assert metrics["early_stopped"] == 1.0
    assert metrics["n_episodes_run"] < 200  # stopped early
    assert cfg.checkpoint_path.is_file()
    saved = torch.load(
        cfg.checkpoint_path, map_location="cpu", weights_only=True
    )
    assert _state_dicts_equal(saved, agent.policy.state_dict())
