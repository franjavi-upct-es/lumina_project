# backend/cognition/training/trainer.py
"""Master orchestrator for the Spartan curriculum.

This module is the *single* entry point invoked by
``scripts.train_agent`` (and indirectly by ``scripts.run_paper_trading``
on cold-start). It wires every cognition-related component and runs the
three-stage curriculum end-to-end.

Phases (high-level)
===================

1. **Behavioural Cloning** — warm-start the policy by imitating an
   oracle (we currently use a simple Kelly-fractional MA-crossover
   policy as the oracle; see :func:`_build_expert_trajectories`).
2. **Domain Randomisation** — PPO on a mix of clean + warped episodes.
3. **Sharpe Optimisation** — PPO with Sharpe-shaped reward and entropy
   annealing.

Failure modes
=============
Each phase has an acceptance gate. If a gate fails, :class:`SpartanCurriculum`
raises ``RuntimeError`` and we exit non-zero so CI can pick it up.

Checkpoint layout
=================
    models/agent/bc.pt          # after Phase A
    models/agent/dr.pt          # after Phase B
    models/agent/best_sharpe.pt # best from Phase C (updated as we go)
    models/agent/final.pt       # alias for the production-served model
    models/agent/manifest.json  # metadata: timestamp, git hash, config
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from datetime import datetime as _datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent, PPOConfig
from backend.cognition.agent.uncertainty_gate import (
    UncertaintyGate,
    UncertaintyGateConfig,
)
from backend.cognition.training.behavioral_cloning import (
    BehavioralCloningTrainer,
)
from backend.cognition.training.curriculum import (
    CurriculumConfig,
    SpartanCurriculum,
)
from backend.cognition.training.domain_randomization import (
    DomainRandomizationRunner,
    DRConfig,
)
from backend.cognition.training.sharpe_optimizer import (
    SharpeOptimizer,
    SharpeOptimizerConfig,
)
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.simulation.environments.base_env import EnvConfig, LuminaTradingEnv
from backend.simulation.generators.adversarial import AdversarialGenerator
from backend.simulation.generators.mixed import MixedGenerator
from backend.simulation.generators.prefetch import PrefetchGenerator
from backend.simulation.generators.scenario_loader import (
    HistoricalEpisodeGenerator,
)
from backend.simulation.generators.synthetic_data import (
    SyntheticEpisodeGenerator,
)

_MODELS_DIR: Path = Path("models/agent")

# Real-mode episodes are daily bars (the ``ohlcv_1m`` table holds daily data).
# 240 ≈ one trading year, matching the encoder's training window.
_DAILY_EPISODE_BARS: int = 240


def _git_commit_hash() -> str:
    """Best-effort attempt to read the current git commit. Returns
    ``"unknown"`` when not in a git checkout."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _encoder_device(encoders: dict | None) -> str | None:
    """Device string of the frozen encoders (for the run manifest)."""
    if not encoders:
        return None
    model = next(iter(encoders.values()))
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return None


def _build_expert_trajectories(
    market_states: np.ndarray | None = None,
    n_samples: int = 4096,
    rng_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (state, action) pairs from a simple oracle policy.

    The oracle is a Kelly-fractional MA-crossover:

        signal = sign(EMA_fast - EMA_slow)
        action[0] = signal × 0.5   (half-Kelly direction)
        action[1] = 0.0            (neutral urgency)
        action[2] = 0.0            (default sizing)
        action[3] = 0.0            (default stop)

    Parameters
    ----------
    market_states
        If provided, uses these real latent states (B, 256).
        Otherwise generates synthetic states.
    """
    rng = np.random.default_rng(rng_seed)

    if market_states is not None:
        n_samples = market_states.shape[0]
        # Pad with zeros for the 4 portfolio channels to match PolicyNetwork input
        portfolio_pad = np.zeros((n_samples, 4), dtype=np.float32)
        states = np.concatenate([market_states, portfolio_pad], axis=1)
    else:
        # Synthetic states: i.i.d. Gaussians plus the 4 bookkeeping channels.
        states = (
            rng.standard_normal((n_samples, NEXUS_OUTPUT_DIM + 4)).astype(
                np.float32
            )
            * 0.1
        )

    # The oracle "signal" is encoded in the first state dim.
    # In real states, this corresponds to the price signal slot 0 of the TFT.
    actions = np.zeros((n_samples, ACTION_DIM), dtype=np.float32)
    actions[:, 0] = 0.5 * np.sign(states[:, 0])
    return states, actions


def train_full_curriculum(
    *,
    episodes_dr: int = 500,
    episodes_sharpe: int = 1000,
    bc_epochs: int = 20,
    device: str | None = None,
    use_historical_bc: bool = False,
    bc_dataset_path: Path | None = None,
    timescale_store=None,
    encoders: dict | None = None,
    encoded_cache_dir: Path | None = None,
    per_timestep_encoding: bool = False,
    held_out_tickers: list[str] | None = None,
    lifelong: bool = False,
    initial_capital: float = 100_000.0,
    observation_lag_steps: int = 0,
    start: _datetime | None = None,
    end: _datetime | None = None,
    ticker: str | None = None,
    lifelong_tickers: list[str] | None = None,
    prefetch_buffer: int = 0,
    num_envs: int = 1,
    turnover_penalty_coef: float = 0.0,
    benchmark_relative_reward: bool = False,
) -> Path:
    """Run the full curriculum and write the final checkpoint.

    Returns the path of the *final* model. Raises ``RuntimeError`` if
    any phase fails its acceptance gate.

    Lifelong mode (``lifelong=True``) replays one continuous single-ticker life
    over ``[start, end]`` starting from ``initial_capital`` (e.g. $100 in the
    1970s), with a data-appearance delay of ``observation_lag_steps`` bars and no
    mid-life drawdown termination, so the agent can make mistakes and recover.
    Requires a real ``timescale_store`` + ``encoders`` and an explicit ``ticker``.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if lifelong and not (timescale_store and encoders):
        raise ValueError(
            "lifelong=True requires a real timescale_store and encoders "
            "(historical mode)."
        )
    # Lifelong training universe: the explicit list if given, else the single
    # narration ticker. Multiple tickers => each episode is a different
    # company's life (diversity that fixes single-path memorisation).
    lifelong_universe: list[str] | None = None
    if lifelong:
        lifelong_universe = lifelong_tickers or ([ticker] if ticker else None)
    # Lifelong perception must move across the decades, so force per-timestep
    # encoding regardless of the caller's default.
    if lifelong:
        per_timestep_encoding = True

    # ----- 1. Build the policy + agent --------------------------------
    # Default to 260 if dataset is provided, or 256+4
    if bc_dataset_path and bc_dataset_path.exists():
        if bc_dataset_path.suffix == ".parquet":
            # Versioned, provenance-rich BC dataset (the rebuilt platform).
            from backend.cognition.training.dataset.loader import (
                load_bc_dataset,
            )

            ds = load_bc_dataset(bc_dataset_path)
            expert_states, expert_actions, expert_weights = (
                ds.states,
                ds.actions,
                ds.weights,
            )
            logger.info(
                "Using versioned BC dataset {} (N={}, dim={}, encoder_fp={}, oracle={})",
                bc_dataset_path,
                expert_states.shape[0],
                expert_states.shape[1],
                ds.manifest.encoder_fingerprint,
                ds.manifest.oracle.name,
            )
        else:
            data = np.load(bc_dataset_path)
            expert_states = data["states"]
            expert_actions = data["actions"]
            expert_weights = data.get("weights")
            logger.info(
                "Using feedback dataset {} (N={}, dim={})",
                bc_dataset_path,
                expert_states.shape[0],
                expert_states.shape[1],
            )
        state_dim = expert_states.shape[1]
    else:
        expert_weights = None
        if use_historical_bc and timescale_store and encoders:
            # Pull a few episodes to get real states for BC
            logger.info(
                "Collecting historical states for Behavioral Cloning..."
            )
            bc_gen = HistoricalEpisodeGenerator(
                timescale_store=timescale_store,
                encoders=encoders,
                start=start,
                end=end,
                episode_length=_DAILY_EPISODE_BARS,
                freq="1d",
                tickers=lifelong_universe,
                cache_dir=encoded_cache_dir,
                per_timestep_encoding=per_timestep_encoding,
                held_out_tickers=held_out_tickers if not lifelong else None,
                lifelong=lifelong,
                allow_synthetic_fallback=False,
            )
            all_states = []
            # Lifelong yields the same long life each call, so one pull already
            # gives thousands of distinct states; random short episodes need a
            # handful stacked together.
            n_pulls = 1 if lifelong else 10
            for _ in range(n_pulls):
                ep = next(iter(bc_gen))
                all_states.append(ep["market_states"])
            market_states = np.vstack(all_states)
            expert_states, expert_actions = _build_expert_trajectories(
                market_states=market_states
            )
        else:
            expert_states, expert_actions = _build_expert_trajectories()
        state_dim = expert_states.shape[1]

    policy = PolicyNetwork(state_dim=state_dim, distribution="gaussian")
    gate = UncertaintyGate(UncertaintyGateConfig())
    agent = PPOAgent(policy, gate, PPOConfig(), device=device)

    # ----- 2. Episode generators --------------------------------------
    used_historical = bool(use_historical_bc and timescale_store and encoders)
    clean_gen: Any
    eval_gen: Any = None
    if used_historical:
        clean_gen = HistoricalEpisodeGenerator(
            timescale_store=timescale_store,
            encoders=encoders,
            start=start,
            end=end,
            episode_length=_DAILY_EPISODE_BARS,
            freq="1d",
            tickers=lifelong_universe,
            cache_dir=encoded_cache_dir,
            per_timestep_encoding=per_timestep_encoding,
            held_out_tickers=held_out_tickers if not lifelong else None,
            lifelong=lifelong,
            allow_synthetic_fallback=False,
        )
        if held_out_tickers and not lifelong:
            # Unseen-ticker OOS: evaluate the Sharpe phase on a generator
            # restricted to the held-out tickers (never seen during training).
            eval_gen = HistoricalEpisodeGenerator(
                timescale_store=timescale_store,
                encoders=encoders,
                episode_length=_DAILY_EPISODE_BARS,
                freq="1d",
                tickers=list(held_out_tickers),
                cache_dir=encoded_cache_dir,
                per_timestep_encoding=per_timestep_encoding,
                allow_synthetic_fallback=False,
            )
            logger.info(
                "Sharpe OOS will be scored on held-out tickers: {}",
                held_out_tickers,
            )
    else:
        clean_gen = SyntheticEpisodeGenerator(
            n_steps=390, process="jump_diffusion"
        )

    # Background prefetch: overlap the CPU episode fetch+encode with GPU training
    # so the GPU does not idle waiting for the next episode. Only worthwhile for
    # the encode-heavy historical path, and only the *clean training* stream is
    # wrapped: the adversarial stream is built on top of it (so it inherits the
    # prefetched episodes for free), while the eval generator stays synchronous
    # to preserve the Sharpe phase's deterministic, reseeded evaluation.
    prefetchers: list[PrefetchGenerator] = []
    if used_historical and prefetch_buffer > 0:
        clean_gen = PrefetchGenerator(clean_gen, buffer_size=prefetch_buffer)
        prefetchers.append(clean_gen)
        logger.info(
            "Episode prefetch enabled (buffer={}); clean+adversarial streams "
            "are produced on a background thread.",
            prefetch_buffer,
        )

    adv_gen = AdversarialGenerator(clean_gen)
    # Projection-mode safety for RL: clamp positions into the feasible set and
    # train on the executed action. The veto/penalty path (the Arena default)
    # overrides the agent's action and then penalises the *original* action,
    # which corrupts PPO credit assignment and stalls learning (DR reward never
    # crosses 0). See EnvConfig.safety_mode.
    env_config = EnvConfig(
        safety_mode="project",
        initial_capital=initial_capital,
        observation_lag_steps=observation_lag_steps,
        turnover_penalty_coef=turnover_penalty_coef,
        benchmark_relative_reward=benchmark_relative_reward,
        # Lifelong: let the agent draw down and recover within one life
        # instead of terminating the episode at the 20% hard kill.
        terminate_on_max_drawdown=not lifelong,
    )
    env = LuminaTradingEnv(clean_gen, env_config)

    # Vectorized DR: each parallel sub-env reads a single clean/adversarial
    # *mix* stream (the per-episode clean/adv switch lives in the generator, not
    # the runner, so it composes with N independently auto-resetting envs).
    dr_config = DRConfig(num_envs=num_envs)
    dr_env_factory = None
    sharpe_env_factory = None
    if num_envs > 1:
        mixed_gen = MixedGenerator(
            clean_gen,
            adv_gen,
            adversarial_fraction=dr_config.adversarial_fraction,
        )

        def dr_env_factory() -> LuminaTradingEnv:
            return LuminaTradingEnv(mixed_gen, env_config)

        # Phase C is *clean* fine-tuning (no adversarial warps), so its parallel
        # envs read the clean stream; evaluation stays single-env/deterministic.
        def sharpe_env_factory() -> LuminaTradingEnv:
            return LuminaTradingEnv(clean_gen, env_config)

        logger.info(
            "Vectorized DR + Sharpe enabled: {} parallel envs batched through "
            "the policy.",
            num_envs,
        )

    # ----- 3. Trainers for each phase ---------------------------------
    bc_trainer = BehavioralCloningTrainer(
        expert_states,
        expert_actions,
        expert_weights=expert_weights,
        device=device,
    )
    dr_runner = DomainRandomizationRunner(
        env, clean_gen, adv_gen, dr_config, env_factory=dr_env_factory
    )
    # Annualise Sharpe by the decision cadence: one step per day for the daily
    # historical path, vs. 252×390 minute-steps for the synthetic minute path.
    annualisation_periods = 252.0 if used_historical else 252.0 * 390.0
    sharpe_opt = SharpeOptimizer(
        env,
        eval_gen if eval_gen is not None else clean_gen,
        SharpeOptimizerConfig(
            checkpoint_path=_MODELS_DIR / "best_sharpe.pt",
            annualisation_periods=annualisation_periods,
            num_envs=num_envs,
        ),
        env_factory=sharpe_env_factory,
    )

    # ----- 4. Curriculum orchestrator ---------------------------------
    # Acceptance gates are cadence-dependent. The defaults in CurriculumConfig
    # are calibrated for the synthetic *minute* path (DR reward summed over 390
    # steps; Sharpe annualised by √(252·390)). The daily historical path has a
    # different reward scale (240-step episodes) and annualisation (√252), so it
    # needs its own thresholds. The daily values below were calibrated from a
    # converged 500-DR / 1000-Sharpe real run (dr_mean_reward≈+1.05,
    # served OOS Sharpe≈0.30); they sit below those observed-healthy numbers
    # with margin so a non-degenerate run passes while a broken one fails.
    gate_overrides: dict[str, float] = (
        {"dr_min_mean_reward": 0.0, "sharpe_min_oos": 0.15}
        if used_historical
        else {}
    )
    curriculum = SpartanCurriculum(
        agent,
        CurriculumConfig(
            bc_epochs=bc_epochs,
            dr_episodes=episodes_dr,
            sharpe_episodes=episodes_sharpe,
            checkpoint_dir=_MODELS_DIR,
            **gate_overrides,
        ),
    )
    # The curriculum restores the best Phase-C checkpoint into ``agent.policy``
    # (== ``policy``) before returning, so the policy saved below is the best
    # one, not the last. It also returns per-stage metrics for the manifest.
    try:
        metrics = curriculum.run(bc_trainer, dr_runner, sharpe_opt)
    finally:
        # Stop the background prefetch workers whether or not a gate failed.
        for pf in prefetchers:
            pf.close()

    # ----- 5. Manifest ------------------------------------------------
    final_path = _MODELS_DIR / "final.pt"
    torch.save(policy.state_dict(), final_path)
    data_mode = (
        "lifelong"
        if lifelong
        else ("historical" if used_historical else "synthetic")
    )
    manifest = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_hash(),
        "device": device,
        "encoder_device": _encoder_device(encoders)
        if used_historical
        else None,
        "prefetch_buffer": prefetch_buffer if used_historical else 0,
        "num_envs": num_envs,
        "turnover_penalty_coef": turnover_penalty_coef,
        "benchmark_relative_reward": benchmark_relative_reward,
        "data_mode": data_mode,
        "lifelong": bool(lifelong),
        "initial_capital": initial_capital,
        "observation_lag_steps": observation_lag_steps,
        "lifelong_ticker": ticker if lifelong else None,
        "lifelong_tickers": list(lifelong_universe)
        if (lifelong and lifelong_universe)
        else None,
        "lifelong_start": start.isoformat() if (lifelong and start) else None,
        "lifelong_end": end.isoformat() if (lifelong and end) else None,
        "encoded_cache_dir": str(encoded_cache_dir)
        if encoded_cache_dir
        else None,
        "per_timestep_encoding": bool(
            per_timestep_encoding and used_historical
        ),
        "held_out_tickers": list(held_out_tickers) if held_out_tickers else [],
        "bc_dataset_path": str(bc_dataset_path) if bc_dataset_path else None,
        "final_source": "best_sharpe.pt",
        "episodes_dr": episodes_dr,
        "episodes_sharpe": episodes_sharpe,
        "bc_epochs": bc_epochs,
        "metrics": metrics,
        "gates": {
            "bc_min_accuracy": curriculum.config.bc_min_accuracy,
            "dr_min_mean_reward": curriculum.config.dr_min_mean_reward,
            "sharpe_min_oos": curriculum.config.sharpe_min_oos,
        },
    }
    (_MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.success(
        f"Curriculum complete. Manifest at {_MODELS_DIR / 'manifest.json'}"
    )
    return final_path
