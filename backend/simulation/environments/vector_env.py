# backend/simulation/environments/vector_env.py
"""Synchronous vectorized wrapper around :class:`LuminaTradingEnv`.

Running ``N`` independent envs and batching the agent's forward pass across
them is the standard way to keep a GPU busy in on-policy RL: instead of a
stream of batch-1 inferences (which leaves the GPU < 30 % utilised), every
decision is a single ``(N, …)`` forward through the policy. This wrapper steps
the ``N`` sub-envs in a plain Python loop (no subprocesses — the per-step env
work is cheap and the win is on the GPU side), exposing a Gym-vector-style API:

    reset()            -> obs            (N, obs_dim)
    step(actions)      -> (next_obs, rewards, dones, infos)

It **auto-resets** any sub-env that terminates/truncates, putting the terminal
observation and the completed episode's cumulative reward in that env's ``info``
so the trainer can score episodes without special-casing boundaries.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from backend.simulation.environments.base_env import LuminaTradingEnv

EnvFactory = Callable[[], LuminaTradingEnv]


class VectorizedTradingEnv:
    """Hold ``N`` :class:`LuminaTradingEnv` and step them in lockstep."""

    def __init__(self, env_fns: list[EnvFactory]):
        if not env_fns:
            raise ValueError(
                "VectorizedTradingEnv needs at least one env factory."
            )
        self.envs: list[LuminaTradingEnv] = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.obs_dim = self.envs[0].obs_dim
        action_shape = self.envs[0].action_space.shape
        assert action_shape is not None, "action_space must have a shape"
        self.action_dim = action_shape[0]
        self._ep_rewards = np.zeros(self.num_envs, dtype=np.float64)

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        obs = []
        for i, env in enumerate(self.envs):
            o, _info = env.reset(seed=None if seed is None else seed + i)
            obs.append(o)
        self._ep_rewards[:] = 0.0
        return np.stack(obs).astype(np.float32)

    # ------------------------------------------------------------------
    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Step all sub-envs with ``actions`` of shape ``(N, action_dim)``.

        Returns ``(next_obs (N, obs_dim), rewards (N,), dones (N,), infos)``.
        A done sub-env is auto-reset: ``next_obs[i]`` is the *new* episode's
        first observation, and ``infos[i]`` carries ``terminal_observation`` and
        ``episode_reward`` (the just-finished episode's cumulative reward).
        """
        next_obs = np.empty((self.num_envs, self.obs_dim), dtype=np.float32)
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=np.float32)
        infos: list[dict] = []
        for i, env in enumerate(self.envs):
            obs_i, reward, terminated, truncated, info = env.step(actions[i])
            done = bool(terminated or truncated)
            self._ep_rewards[i] += float(reward)
            if done:
                info = {
                    **info,
                    "terminal_observation": obs_i,
                    "episode_reward": float(self._ep_rewards[i]),
                }
                self._ep_rewards[i] = 0.0
                obs_i, _ = env.reset()
            next_obs[i] = obs_i
            rewards[i] = reward
            dones[i] = 1.0 if done else 0.0
            infos.append(info)
        return next_obs, rewards, dones, infos

    # ------------------------------------------------------------------
    def close(self) -> None:
        for env in self.envs:
            close = getattr(env, "close", None)
            if callable(close):
                close()
