# tests/simulation/test_vector_env.py
"""Tests for the synchronous vectorized trading env + mixed generator."""

from __future__ import annotations

import numpy as np

from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.simulation.environments.base_env import EnvConfig, LuminaTradingEnv
from backend.simulation.environments.vector_env import VectorizedTradingEnv
from backend.simulation.generators.mixed import MixedGenerator
from backend.simulation.generators.synthetic_data import (
    SyntheticEpisodeGenerator,
)


def _env_factory(n_steps: int = 6):
    def make() -> LuminaTradingEnv:
        gen = SyntheticEpisodeGenerator(
            n_steps=n_steps, process="gbm", rng=np.random.default_rng(0)
        )
        return LuminaTradingEnv(gen, EnvConfig(safety_mode="project"))

    return make


def test_vector_env_reset_and_step_shapes() -> None:
    venv = VectorizedTradingEnv([_env_factory() for _ in range(4)])
    obs = venv.reset()
    assert obs.shape == (4, NEXUS_OUTPUT_DIM + 4)
    actions = np.zeros((4, ACTION_DIM), dtype=np.float32)
    next_obs, rewards, dones, infos = venv.step(actions)
    assert next_obs.shape == (4, NEXUS_OUTPUT_DIM + 4)
    assert rewards.shape == (4,)
    assert dones.shape == (4,)
    assert len(infos) == 4


def test_vector_env_auto_resets_and_reports_episode_reward() -> None:
    """Stepping past the (short) episode length must auto-reset each sub-env and
    surface the finished episode's cumulative reward in info."""
    venv = VectorizedTradingEnv([_env_factory(n_steps=5) for _ in range(3)])
    venv.reset()
    actions = np.zeros((3, ACTION_DIM), dtype=np.float32)
    saw_episode_reward = False
    for _ in range(10):  # well past the 5-bar episode
        _next_obs, _rewards, dones, infos = venv.step(actions)
        for info in infos:
            if "episode_reward" in info:
                saw_episode_reward = True
                assert "terminal_observation" in info
        if dones.any():
            break
    assert saw_episode_reward


def test_mixed_generator_respects_fraction() -> None:
    class _Tagged:
        def __init__(self, tag):
            self.tag = tag

        def __iter__(self):
            return self

        def __next__(self):
            return {"src": self.tag}

    rng = np.random.default_rng(0)
    mixed = MixedGenerator(
        _Tagged("clean"), _Tagged("adv"), adversarial_fraction=0.3, rng=rng
    )
    draws = [next(mixed)["src"] for _ in range(2000)]
    adv_frac = draws.count("adv") / len(draws)
    assert 0.25 < adv_frac < 0.35  # ≈ 0.30
