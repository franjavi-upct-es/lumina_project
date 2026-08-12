# backend/cognition/training/sharpe_optimizer.py
"""Sharpe-ratio fine-tuner — Spartan Phase C.

In the previous phase the agent maximised raw episode reward (basically
total PnL). That is not what we ultimately care about: a strategy with
high mean return but huge variance is unusable in production. Phase C
shifts the optimisation target from PnL to risk-adjusted return by
swapping the environment's reward function for an *incremental Sharpe*
estimator (Moody & Saffell, 2001).

Specifically the reward signal becomes

    Δ Sharpe_t ≈ (r_t − μ̂_t) / σ̂_t

with exponentially-decaying μ̂_t and σ̂_t. This rewards the policy for
producing returns that are *consistent* relative to their own volatility.

Entropy annealing
=================
We cosine-anneal ``entropy_coef`` from 0.01 → 0.001 over the full
training run. In Phase B exploration is essential; in Phase C we want
the policy to commit to the strategies it has discovered. Annealing
preserves the early exploration without paying its cost forever.

Best-checkpoint selection & early stopping
==========================================
PPO on a non-stationary, shaped reward can *degrade* late in training:
the out-of-sample (OOS) Sharpe peaks and then collapses. To avoid
shipping a degraded policy we:

* evaluate on a held-out, **fixed-seed** clean set every
  ``eval_every_n_episodes`` so successive evals are directly comparable;
* select on a **smoothed** OOS signal (rolling mean of the last few
  evals) so a single lucky spike cannot win;
* persist the best policy to ``models/agent/best_sharpe.pt`` *and* keep
  it in memory;
* **early-stop** once the smoothed OOS has not improved for ``patience``
  evals (after ``min_episodes``); and
* **restore the best weights into the agent** before returning, so the
  caller's ``final.pt`` is the best policy — not the last one.

This mirrors the proven pattern in
:class:`backend.cognition.training.behavioral_cloning.BehavioralCloningTrainer`.

Note on magnitudes
==================
The reported Sharpe is *annualised* by ``√(252·390) ≈ 313`` decision
steps/year, so a per-step incremental Sharpe of ~0.16 surfaces as ~50.
These are synthetic-environment, risk-adjusted training signals — useful
for *relative* model selection, not directly comparable to a real-world
annual Sharpe. The raw per-step value is logged alongside the annualised
one to keep that distinction explicit.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import torch
from loguru import logger

from backend.cognition.agent.ppo_agent import PPOAgent
from backend.simulation.environments.base_env import LuminaTradingEnv
from backend.simulation.environments.reward_functions import IncrementalSharpe
from backend.simulation.environments.vector_env import VectorizedTradingEnv


@dataclass
class SharpeOptimizerConfig:
    eval_every_n_episodes: int = 50
    eval_episodes: int = 30
    """Held-out episodes per evaluation. Higher = less noisy OOS estimate."""
    eval_seed: int = 12345
    """Fixed seed for the eval generator so every checkpoint is scored on
    the *same* held-out episodes (comparable across the run)."""
    smoothing_window: int = 3
    """Number of recent OOS evals averaged for best-checkpoint selection.
    Smooths out single-eval spikes."""
    improvement_margin: float = 0.0
    """A new (smoothed) eval must beat the incumbent best by at least this
    margin to be accepted. Guards against churn on noise."""
    patience: int = 5
    """Stop after this many consecutive evals without improvement."""
    min_episodes: int = 100
    """Never early-stop before this many episodes have run."""
    entropy_start: float = 0.01
    entropy_end: float = 0.001
    target_kl: float | None = 0.05
    """Per-update KL trust region for Phase C. The global PPO default
    (0.2) is loose enough to permit catastrophic drift over a long run;
    tighten it here. ``None`` leaves the agent's own value untouched."""
    checkpoint_path: Path = Path("models/agent/best_sharpe.pt")
    annualisation_periods: float = 252.0 * 390.0
    """Number of decision steps per year. NYSE: 252 trading days × 390 minutes."""
    num_envs: int = 1
    """Parallel environments for training collection. ``1`` keeps the original
    per-episode loop; ``> 1`` batches the agent forward pass across ``num_envs``
    envs (vectorized rollouts) to raise GPU utilisation. Requires an
    ``env_factory`` on the optimizer. Evaluation always stays single-env and
    deterministic, so OOS scoring/best-checkpoint selection are unaffected."""
    update_every_n_steps: int = 2048
    """PPO update cadence (total transitions) for the vectorized path."""


class SharpeOptimizer:
    """Phase-C trainer. See module docstring for the design rationale."""

    def __init__(
        self,
        env: LuminaTradingEnv,
        eval_generator,
        config: SharpeOptimizerConfig | None = None,
        env_factory: Callable[[], LuminaTradingEnv] | None = None,
    ):
        self.env = env
        self.eval_gen = eval_generator
        self.config = config or SharpeOptimizerConfig()
        self.config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        # Builds a fresh training env for the vectorized path (config.num_envs>1).
        # Evaluation still uses ``self.env`` (single, deterministic).
        self.env_factory = env_factory

    # ------------------------------------------------------------------
    @staticmethod
    def _cosine_decay(start: float, end: float, step: int, total: int) -> float:
        """Cosine decay from ``start`` to ``end`` over ``total`` steps."""
        if total <= 0:
            return end
        progress = min(1.0, max(0.0, step / total))
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))

    # ------------------------------------------------------------------
    def _annualise(self, per_step_sharpe: float) -> float:
        return per_step_sharpe * math.sqrt(self.config.annualisation_periods)

    # ------------------------------------------------------------------
    def _evaluate(self, agent: PPOAgent) -> tuple[float, float]:
        """Run held-out episodes on a *fixed-seed* clean set.

        Returns ``(annualised_sharpe, raw_per_step_sharpe)`` averaged over
        the eval episodes. The eval generator's RNG is reseeded to
        ``config.eval_seed`` for the duration of the eval and restored
        afterwards, so evaluation is reproducible across checkpoints
        without perturbing the training RNG stream.
        """
        episode_sharpes: list[float] = []
        original_gen = self.env.gen
        # Reseed the eval generator deterministically, preserving the
        # training RNG so the main loop's episode stream is undisturbed.
        saved_rng = getattr(self.eval_gen, "rng", None)
        if saved_rng is not None:
            self.eval_gen.rng = np.random.default_rng(self.config.eval_seed)
        self.env.gen = self.eval_gen
        try:
            for i in range(self.config.eval_episodes):
                obs, _info = self.env.reset(seed=self.config.eval_seed + i)
                sharpe_tracker = IncrementalSharpe()
                done = False
                last_sharpe = 0.0
                while not done:
                    action, _lp, _v, _u, _vetoed = agent.act(
                        obs, deterministic=True
                    )
                    obs, reward, terminated, truncated, _info = self.env.step(
                        action
                    )
                    done = bool(terminated or truncated)
                    last_sharpe = sharpe_tracker.update(float(reward))
                episode_sharpes.append(last_sharpe)
        finally:
            self.env.gen = original_gen
            if saved_rng is not None:
                self.eval_gen.rng = saved_rng
        if not episode_sharpes:
            return 0.0, 0.0
        raw = float(np.mean(episode_sharpes))
        return self._annualise(raw), raw

    # ------------------------------------------------------------------
    @staticmethod
    def _snapshot(agent: PPOAgent) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in agent.policy.state_dict().items()
        }

    # ------------------------------------------------------------------
    def run(self, agent: PPOAgent, episodes: int) -> dict[str, float]:
        """Run the fine-tuning phase.

        Returns a metrics dict consumed by :class:`SpartanCurriculum`:

            best_oos        — best (smoothed-selected) annualised OOS Sharpe
            best_oos_raw    — the per-step (un-annualised) counterpart
            served_oos      — OOS Sharpe of the policy actually left in the
                              agent (== best after the restore below)
            n_updates       — number of PPO update calls
            n_episodes_run  — episodes actually executed (may be < episodes
                              if early-stopped)
            early_stopped   — 1.0 if early stopping fired, else 0.0
        """
        if self.config.num_envs > 1:
            if self.env_factory is None:
                raise ValueError(
                    "SharpeOptimizerConfig.num_envs > 1 requires an env_factory."
                )
            return self._run_vectorized(agent, episodes)

        # Tighten the per-update KL trust region for this phase.
        saved_target_kl = agent.config.target_kl
        if self.config.target_kl is not None:
            agent.config.target_kl = self.config.target_kl
            logger.info("Phase C: target_kl set to {}", self.config.target_kl)

        best_score = -math.inf  # smoothed selection score
        best_oos = -math.inf  # raw annualised OOS at the best point
        best_oos_raw = 0.0  # per-step OOS at the best point
        best_state: dict[str, torch.Tensor] | None = None
        recent_oos: deque[float] = deque(maxlen=self.config.smoothing_window)
        trigger_times = 0
        early_stopped = False
        n_updates = 0
        last_ep = 0

        try:
            for ep_idx in range(episodes):
                last_ep = ep_idx + 1
                # Anneal entropy coefficient.
                agent.config.entropy_coef = self._cosine_decay(
                    self.config.entropy_start,
                    self.config.entropy_end,
                    ep_idx,
                    episodes,
                )

                obs, _info = self.env.reset()
                sharpe_tracker = IncrementalSharpe()
                done = False
                shaped_reward = 0.0
                while not done:
                    action, log_prob, value, uncertainty, _vetoed = agent.act(
                        obs, apply_gate=False
                    )
                    next_obs, reward, terminated, truncated, _info = (
                        self.env.step(action)
                    )
                    shaped_reward = sharpe_tracker.update(float(reward))
                    done = bool(terminated or truncated)
                    agent.record(
                        state=obs,
                        action=action,
                        log_prob=log_prob,
                        value=value,
                        reward=shaped_reward,
                        done=done,
                        uncertainty=uncertainty,
                    )
                    obs = next_obs
                agent.update(last_value=0.0)
                n_updates += 1

                if (ep_idx + 1) % self.config.eval_every_n_episodes == 0:
                    oos_sharpe, oos_raw = self._evaluate(agent)
                    recent_oos.append(oos_sharpe)
                    smoothed = float(np.mean(recent_oos))
                    mlflow.log_metric("sharpe_oos", oos_sharpe, step=ep_idx + 1)
                    mlflow.log_metric(
                        "sharpe_oos_raw", oos_raw, step=ep_idx + 1
                    )
                    mlflow.log_metric(
                        "sharpe_oos_smoothed", smoothed, step=ep_idx + 1
                    )
                    logger.info(
                        f"Sharpe ep {ep_idx + 1}: OOS annualised={oos_sharpe:.3f} "
                        f"(raw/step={oos_raw:.5f}, smoothed={smoothed:.3f})"
                    )

                    if smoothed > best_score + self.config.improvement_margin:
                        best_score = smoothed
                        best_oos = oos_sharpe
                        best_oos_raw = oos_raw
                        best_state = self._snapshot(agent)
                        trigger_times = 0
                        torch.save(best_state, self.config.checkpoint_path)
                        logger.success(
                            f"New best checkpoint: smoothed OOS={smoothed:.3f} "
                            f"saved to {self.config.checkpoint_path}",
                        )
                    else:
                        trigger_times += 1
                        if (
                            trigger_times >= self.config.patience
                            and (ep_idx + 1) >= self.config.min_episodes
                        ):
                            early_stopped = True
                            logger.warning(
                                f"Phase C early stop at ep {ep_idx + 1}: "
                                f"no improvement for {trigger_times} evals "
                                f"(best smoothed OOS={best_score:.3f})."
                            )
                            break
        finally:
            agent.config.target_kl = saved_target_kl

        return self._finalize(
            agent,
            best_state=best_state,
            best_oos=best_oos,
            best_oos_raw=best_oos_raw,
            n_updates=n_updates,
            n_episodes_run=last_ep,
            early_stopped=early_stopped,
        )

    # ------------------------------------------------------------------
    def _finalize(
        self,
        agent: PPOAgent,
        *,
        best_state: dict[str, torch.Tensor] | None,
        best_oos: float,
        best_oos_raw: float,
        n_updates: int,
        n_episodes_run: int,
        early_stopped: bool,
    ) -> dict[str, float]:
        """Restore the best policy and build the metrics dict (shared by both
        the single-env and vectorized training paths)."""
        # Restore the best policy into the agent so the caller serves the
        # best checkpoint as final.pt — not the (possibly degraded) last one.
        if best_state is not None:
            agent.policy.load_state_dict(best_state)
            served_oos, _served_raw = self._evaluate(agent)
            logger.success(
                f"Restored best Phase-C policy into agent "
                f"(best OOS={best_oos:.3f}, served OOS={served_oos:.3f})."
            )
        else:
            # No eval ever improved (e.g. episodes < eval_every_n_episodes).
            # Fall back to the last policy and persist it so best_sharpe.pt
            # exists; the curriculum gate will catch a genuinely bad run.
            logger.warning(
                "Phase C produced no evaluated checkpoint; serving the last "
                "policy. Consider episodes >= eval_every_n_episodes."
            )
            served_oos, served_raw = self._evaluate(agent)
            best_oos, best_oos_raw = served_oos, served_raw
            torch.save(self._snapshot(agent), self.config.checkpoint_path)

        return {
            "best_oos": float(best_oos) if math.isfinite(best_oos) else 0.0,
            "best_oos_raw": float(best_oos_raw),
            "served_oos": float(served_oos),
            "n_updates": float(n_updates),
            "n_episodes_run": float(n_episodes_run),
            "early_stopped": 1.0 if early_stopped else 0.0,
        }

    # ------------------------------------------------------------------
    def _run_vectorized(
        self, agent: PPOAgent, episodes: int
    ) -> dict[str, float]:
        """Vectorized counterpart of :meth:`run`.

        Trains on ``num_envs`` parallel envs, each carrying its **own**
        incremental-Sharpe tracker (reset on that env's episode boundary), so
        the per-episode reward shaping is preserved while the agent forward pass
        is batched across envs. PPO updates fire every
        ``update_every_n_steps`` transitions. Evaluation, best-checkpoint
        selection and early stopping are byte-for-byte the single-env logic and
        run on the deterministic single-env :meth:`_evaluate`, so OOS scoring and
        the curriculum gate are unchanged.
        """
        assert self.env_factory is not None  # guaranteed by run()
        n_envs = self.config.num_envs
        venv = VectorizedTradingEnv([self.env_factory for _ in range(n_envs)])
        trackers = [IncrementalSharpe() for _ in range(n_envs)]
        t_chunk = max(1, self.config.update_every_n_steps // n_envs)

        saved_target_kl = agent.config.target_kl
        if self.config.target_kl is not None:
            agent.config.target_kl = self.config.target_kl
            logger.info(
                "Phase C[vec x{}]: target_kl set to {}",
                n_envs,
                self.config.target_kl,
            )

        best_score = -math.inf
        best_oos = -math.inf
        best_oos_raw = 0.0
        best_state: dict[str, torch.Tensor] | None = None
        recent_oos: deque[float] = deque(maxlen=self.config.smoothing_window)
        trigger_times = 0
        early_stopped = False
        n_updates = 0
        completed = 0
        next_eval_at = self.config.eval_every_n_episodes

        obs = venv.reset()
        try:
            while completed < episodes:
                # Anneal entropy by episode progress (same schedule as run()).
                agent.config.entropy_coef = self._cosine_decay(
                    self.config.entropy_start,
                    self.config.entropy_end,
                    completed,
                    episodes,
                )
                s_buf, a_buf, lp_buf, v_buf, r_buf, d_buf = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for _ in range(t_chunk):
                    actions, log_probs, values, _u, _v = agent.act_batch(
                        obs, apply_gate=False
                    )
                    next_obs, raw_rewards, dones, _infos = venv.step(actions)
                    # Per-env incremental-Sharpe shaping (Moody & Saffell).
                    shaped = np.empty(n_envs, dtype=np.float32)
                    for i in range(n_envs):
                        shaped[i] = trackers[i].update(float(raw_rewards[i]))
                    s_buf.append(obs)
                    a_buf.append(actions)
                    lp_buf.append(log_probs)
                    v_buf.append(values)
                    r_buf.append(shaped)
                    d_buf.append(dones)
                    obs = next_obs
                    for i in range(n_envs):
                        if dones[i]:
                            trackers[i] = IncrementalSharpe()  # fresh episode
                            completed += 1
                    if completed >= episodes:
                        break

                last_values = agent.value_batch(obs)
                agent.update_from_rollout(
                    states=np.asarray(s_buf, dtype=np.float32),
                    actions=np.asarray(a_buf, dtype=np.float32),
                    log_probs=np.asarray(lp_buf, dtype=np.float32),
                    values=np.asarray(v_buf, dtype=np.float32),
                    rewards=np.asarray(r_buf, dtype=np.float32),
                    dones=np.asarray(d_buf, dtype=np.float32),
                    last_values=last_values,
                )
                n_updates += 1

                if completed >= next_eval_at:
                    next_eval_at += self.config.eval_every_n_episodes
                    oos_sharpe, oos_raw = self._evaluate(agent)
                    recent_oos.append(oos_sharpe)
                    smoothed = float(np.mean(recent_oos))
                    mlflow.log_metric("sharpe_oos", oos_sharpe, step=completed)
                    mlflow.log_metric("sharpe_oos_raw", oos_raw, step=completed)
                    mlflow.log_metric(
                        "sharpe_oos_smoothed", smoothed, step=completed
                    )
                    logger.info(
                        f"Sharpe[vec x{n_envs}] {completed} ep: OOS "
                        f"annualised={oos_sharpe:.3f} (raw/step={oos_raw:.5f}, "
                        f"smoothed={smoothed:.3f})"
                    )
                    if smoothed > best_score + self.config.improvement_margin:
                        best_score = smoothed
                        best_oos = oos_sharpe
                        best_oos_raw = oos_raw
                        best_state = self._snapshot(agent)
                        trigger_times = 0
                        torch.save(best_state, self.config.checkpoint_path)
                        logger.success(
                            f"New best checkpoint: smoothed OOS={smoothed:.3f} "
                            f"saved to {self.config.checkpoint_path}"
                        )
                    else:
                        trigger_times += 1
                        if (
                            trigger_times >= self.config.patience
                            and completed >= self.config.min_episodes
                        ):
                            early_stopped = True
                            logger.warning(
                                f"Phase C[vec] early stop at {completed} ep: "
                                f"no improvement for {trigger_times} evals "
                                f"(best smoothed OOS={best_score:.3f})."
                            )
                            break
        finally:
            agent.config.target_kl = saved_target_kl
            venv.close()

        return self._finalize(
            agent,
            best_state=best_state,
            best_oos=best_oos,
            best_oos_raw=best_oos_raw,
            n_updates=n_updates,
            n_episodes_run=completed,
            early_stopped=early_stopped,
        )
