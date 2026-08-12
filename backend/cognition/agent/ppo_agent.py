# backend/cognition/agent/ppo_agent.py
"""Proximal Policy Optimization agent for Lumina V3.

PPO recap
---------
PPO (Schulman et al., 2017) optimises the policy by maximising the
clipped surrogate objective

    L^{CLIP}(θ) = E_t [ min( r_t(θ) Â_t,  clip(r_t(θ), 1-ε, 1+ε) Â_t ) ]

where r_t(θ) = π_θ(a_t | s_t) / π_{θ_old}(a_t | s_t) is the importance ratio
and Â_t is the Generalised Advantage Estimate (GAE; Schulman et al., 2016)

    δ_t   = r_t + γ V(s_{t+1}) (1 - d_t) - V(s_t)
    Â_t   = δ_t + (γ λ) δ_{t+1} (1 - d_{t+1}) + (γ λ)² δ_{t+2} ...

Total loss combines policy, value, and entropy bonus:

    L = L^{CLIP} − c_v · L^{VF} + c_H · H[π]

where L^{VF} is the *clipped* value loss (we clip the change in V_φ to
within ε to mirror the policy clip; this matches the SB3 implementation).

Notes specific to Lumina V3
---------------------------
* Action space is 4-dimensional and squashed-Gaussian.
* The Uncertainty Gate sits *outside* this class; the agent always queries
  it via the helper ``act()`` and replaces the policy action with the gate's
  defensive action when needed. The gate's veto is **NOT** logged into the
  rollout buffer — we want the policy to keep learning what *it* would have
  done, not what the gate forced.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from loguru import logger

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.uncertainty_gate import UncertaintyGate
from backend.config.constants import MC_DROPOUT_SAMPLES


# ----------------------------------------------------------------------
# Hyper-parameter container
# ----------------------------------------------------------------------
@dataclass
class PPOConfig:
    """All knobs of the PPO update step.

    Defaults are the standard values from "PPO Implementation Details"
    (Engstrom et al., 2020) and proved stable in our internal experiments.
    """

    gamma: float = 0.99
    """Discount factor. 0.99 → effective horizon ≈ 100 steps. Stay below
    1.0 to avoid divergence on very long episodes."""
    gae_lambda: float = 0.95
    """GAE λ — bias/variance trade-off. λ→1 = high-variance MC return,
    λ→0 = high-bias TD(0). 0.95 is the field-standard sweet spot."""
    clip_range: float = 0.2
    """ε in the policy clip. Smaller ε = smaller per-update step = more
    stable but slower learning."""
    clip_range_vf: float = 0.2
    """ε for the value-function clip; usually equal to clip_range."""
    value_coef: float = 0.5
    """c_v — weight of the value loss in the total objective."""
    entropy_coef: float = 0.01
    """c_H — exploration bonus. Decay this towards 0 in late training."""
    max_grad_norm: float = 0.5
    """Global gradient clip (L2 norm). PPO is sensitive to this."""
    epochs_per_update: int = 10
    """Number of times to iterate over the rollout buffer."""
    batch_size: int = 64
    lr: float = 3e-4
    """Adam learning rate. PPO is robust over a wide range, but 3e-4
    is the standard."""
    target_kl: float = 0.2
    """If approx. KL divergence between π_θ and π_{θ_old} exceeds 1.5x
    this value, we early-stop the update. Prevents catastrophic drift."""


# ----------------------------------------------------------------------
# Rollout buffer
# ----------------------------------------------------------------------
@dataclass
class RolloutBuffer:
    """Append-only storage for one rollout of trajectories.

    Memory layout: list-of-lists, converted to NumPy arrays only at
    update time. This is fine for our buffer sizes (≤ 4096) and is
    much simpler than circular ring buffers.
    """

    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    dones: list = field(default_factory=list)
    uncertainties: list = field(default_factory=list)

    def add(
        self, state, action, log_prob, value, reward, done, uncertainty
    ) -> None:
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)
        self.uncertainties.append(uncertainty)

    def clear(self) -> None:
        for name in (
            "states",
            "actions",
            "log_probs",
            "values",
            "rewards",
            "dones",
            "uncertainties",
        ):
            getattr(self, name).clear()

    def __len__(self) -> int:
        return len(self.states)


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------
class PPOAgent:
    """High-level PPO orchestrator.

    Public API
    ----------
    act(state)        → (action, log_prob, value, uncertainty, vetoed)
    record(...)       → append a transition to the rollout buffer
    update(last_value)→ run K epochs of PPO updates, return metrics dict
    """

    def __init__(
        self,
        policy: PolicyNetwork,
        uncertainty_gate: UncertaintyGate,
        config: PPOConfig | None = None,
        device: str = "cuda",
        mc_samples: int = MC_DROPOUT_SAMPLES,
    ):
        if mc_samples < 1:
            raise ValueError("mc_samples must be at least 1")
        self.policy = policy.to(device)
        self.gate = uncertainty_gate
        self.config = config or PPOConfig()
        self.device = device
        self.mc_samples = mc_samples
        self.optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=self.config.lr,
            eps=1e-5,
        )
        self.buffer = RolloutBuffer()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        state: np.ndarray,
        deterministic: bool = False,
        apply_gate: bool = True,
    ) -> tuple[np.ndarray, float, float, float, bool]:
        """Decide on an action for the given state, with epistemic safeguards.

        Steps
        -----
        1. Convert state to tensor.
        2. Run N Monte-Carlo Dropout *modes* (policy in train mode).
        3. Aggregate those modes → epistemic uncertainty. Distribution noise is
           deliberately excluded from this score.
        4. Ask the Uncertainty Gate whether to veto.
        5. Draw one executable action and return its exact log probability.

        Training callers must use ``apply_gate=False``. A gate-substituted
        defensive action was not sampled from the policy and therefore cannot
        be inserted into a PPO rollout with the policy action's log probability.
        """
        s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)

        # --- MC-Dropout sampling ----------------------------------------
        was_training = self.policy.training
        self.policy.train()  # enables dropout
        action_samples = np.zeros(
            (self.mc_samples, self.policy.actor.action_dim), dtype=np.float32
        )
        for i in range(self.mc_samples):
            sampled, _value = self.policy.sample(s, deterministic=True)
            action_samples[i] = sampled.action.cpu().numpy().squeeze(0)
        self.policy.train(was_training)

        # --- Epistemic aggregate ---------------------------------------
        uncertainty = UncertaintyGate.aggregate_action_samples(action_samples)

        # One executable action and the probability/value from the very same
        # forward pass. This preserves PPO's old-log-probability invariant.
        if deterministic:
            self.policy.eval()
        sampled, value = self.policy.sample(s, deterministic=deterministic)
        self.policy.train(was_training)
        action = sampled.action.cpu().numpy().squeeze(0)
        log_prob = sampled.log_prob.item()
        scalar_value = value.item()

        # --- Gate decision ---------------------------------------------
        if apply_gate and self.gate.should_veto(uncertainty):
            return (
                self.gate.defensive_action(self.policy.actor.action_dim),
                log_prob,
                scalar_value,
                uncertainty,
                True,
            )

        return action, log_prob, scalar_value, uncertainty, False

    # ------------------------------------------------------------------
    @staticmethod
    def _attention_pool(
        candidates: np.ndarray,
        values: np.ndarray,
        query: np.ndarray,
        temperature: float,
    ) -> np.ndarray:
        """Self-attention over the agent's *own* candidate decisions.

        Treats each Monte-Carlo candidate action as a token. The attention
        score combines (a) the critic's value estimate for that candidate — how
        promising the agent itself rated it — with (b) the cosine similarity to
        the running ``query`` (the current consensus decision), so the agent
        attends more to coherent, higher-value proposals. A softmax turns the
        scores into weights and the committed action is their weighted sum.

        This is content-based attention over the deliberation trace; it does
        **not** read market data — only the agent's candidate actions/values,
        all derived from the single fixed decision-time observation.
        """
        # Normalise value scores (guard zero variance).
        v = values.astype(np.float64)
        v = (v - v.mean()) / (v.std() + 1e-8)
        # Cosine similarity of each candidate to the running consensus query.
        q_norm = np.linalg.norm(query) + 1e-8
        cand_norm = np.linalg.norm(candidates, axis=1) + 1e-8
        sim = (candidates @ query) / (cand_norm * q_norm)
        scores = temperature * (v + sim)
        scores -= scores.max()  # numerical stability
        weights = np.exp(scores)
        weights /= weights.sum()
        return (weights[:, None] * candidates).sum(axis=0).astype(np.float32)

    @torch.no_grad()
    def deliberate(
        self,
        state: np.ndarray,
        budget_ms: float,
        deterministic: bool = False,
        attention_temperature: float = 1.0,
        convergence_tol: float = 1e-3,
    ) -> tuple[np.ndarray, float, float, float, bool]:
        """Spend up to ``budget_ms`` *actively re-analysing* the decision.

        Inference is well under 100 ms, so when given a 500 ms–1 s budget (the
        live data-appearance delay) the agent does not idle: it keeps drawing
        Monte-Carlo Dropout candidate actions — its competing "thoughts" — and,
        after every round, runs :meth:`_attention_pool` over **all** candidates
        gathered so far. Each round's pooled action becomes the next round's
        attention *query*, so the agent iteratively attends over and refines its
        own reasoning until the committed action stabilises
        (``convergence_tol``) or the budget runs out — "keep thinking until the
        move is clearly worth the risk".

        No-lookahead guarantee
        ----------------------
        Deliberation is a pure function of the single decision-time observation
        ``state``: this method receives no environment handle, no price series,
        and no future bars. Every candidate, value and attention weight is
        derived from that one observation (already lagged by
        ``EnvConfig.observation_lag_steps`` on the sim side), so spending more
        thinking time can never let the agent peek at — or trade on — prices it
        would not yet have seen. It re-weighs *its own analyses*, not the future.

        The gate is consulted **once** on the pooled uncertainty so its rolling
        state advances by exactly one decision. Falls back to a single
        :meth:`act` when ``budget_ms <= 0``. Returns the same 5-tuple as
        :meth:`act`.
        """
        if budget_ms <= 0.0:
            return self.act(state, deterministic=deterministic)

        s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        action_dim = self.policy.actor.action_dim

        was_training = self.policy.training
        self.policy.train()  # enables dropout (epistemic sampling)

        samples: list[np.ndarray] = []
        values: list[float] = []
        deadline = time.perf_counter() + budget_ms / 1000.0
        committed = np.zeros(action_dim, dtype=np.float32)  # initial query
        # Always take at least one round; keep re-analysing until the committed
        # action stabilises or the thinking budget is spent.
        while True:
            for _ in range(self.mc_samples):
                # Distribution modes isolate dropout/model uncertainty from
                # aleatoric exploration noise.
                sampled, value = self.policy.sample(s, deterministic=True)
                samples.append(sampled.action.cpu().numpy().squeeze(0))
                values.append(value.item())
            cand = np.asarray(samples, dtype=np.float32)
            pooled = self._attention_pool(
                cand,
                np.asarray(values, dtype=np.float32),
                committed,
                attention_temperature,
            )
            converged = bool(
                np.linalg.norm(pooled - committed) < convergence_tol
            )
            committed = pooled
            if converged or time.perf_counter() >= deadline:
                break

        self.policy.train(was_training)

        action_samples = np.asarray(samples, dtype=np.float32)
        uncertainty = UncertaintyGate.aggregate_action_samples(action_samples)

        # The pooled action was not itself sampled. Evaluate its exact density
        # and value under the dropout-free policy used for committed decisions.
        self.policy.eval()
        committed_t = torch.from_numpy(committed).unsqueeze(0).to(self.device)
        log_prob_t, _entropy, value_t = self.policy.evaluate_actions(
            s, committed_t
        )
        self.policy.train(was_training)
        committed_log_prob = log_prob_t.item()
        committed_value = value_t.item()

        # Single gate consultation for this decision (pooled evidence).
        if self.gate.should_veto(uncertainty):
            return (
                self.gate.defensive_action(action_dim),
                committed_log_prob,
                committed_value,
                uncertainty,
                True,
            )

        # The committed action is the attention-refined consensus of the
        # agent's own deliberation (the same object whether or not ``deterministic``
        # is set — deliberation already collapses the stochasticity).
        return (
            committed,
            committed_log_prob,
            committed_value,
            uncertainty,
            False,
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def act_batch(
        self,
        states: np.ndarray,
        apply_gate: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batched ``act`` for N independent states.

        Folds the per-state ``mc_samples`` loop into a single forward pass
        of shape (N * M, state_dim) — useful when the environment exposes
        several sub-agents (e.g. one per asset) that must be queried at the
        same timestep. The gate is still consulted *per state* because it
        is a stateful object (see [[uncertainty_gate]]).
        """
        s = torch.from_numpy(states).float().to(self.device)  # (N, D)
        n_states, state_dim = s.shape
        m = self.mc_samples
        action_dim = self.policy.actor.action_dim

        was_training = self.policy.training
        self.policy.train()  # enables dropout

        # Replicate each state M times: (M, N, D) → (M*N, D)
        s_rep = (
            s.unsqueeze(0)
            .expand(m, n_states, state_dim)
            .reshape(m * n_states, state_dim)
        )
        sampled_mc, _value_mc = self.policy.sample(s_rep, deterministic=True)

        self.policy.train(was_training)

        # (M, N, A): distribution modes under different dropout masks.
        actions_mc = sampled_mc.action.view(m, n_states, action_dim)

        # Per-state epistemic uncertainty = mean over action dims of std across MC samples
        if m >= 2:
            uncertainties_t = actions_mc.std(dim=0, unbiased=True).mean(dim=-1)
        else:
            uncertainties_t = torch.zeros(n_states, device=self.device)

        sampled, value = self.policy.sample(s, deterministic=False)
        actions = sampled.action.cpu().numpy()
        log_probs = sampled.log_prob.cpu().numpy()
        values = value.cpu().numpy()
        uncertainties = uncertainties_t.cpu().numpy()

        vetoed = np.zeros(n_states, dtype=bool)
        for i in range(n_states) if apply_gate else ():
            if self.gate.should_veto(float(uncertainties[i])):
                actions[i] = self.gate.defensive_action(action_dim)
                vetoed[i] = True

        return actions, log_probs, values, uncertainties, vetoed

    # ------------------------------------------------------------------
    @torch.no_grad()
    def value_batch(self, states: np.ndarray) -> np.ndarray:
        """Critic value V(s) for ``N`` states, with no dropout and no gate.

        Used to bootstrap the GAE of a truncated vectorized rollout without
        perturbing the Uncertainty Gate's rolling state (which :meth:`act_batch`
        would advance).
        """
        s = torch.from_numpy(states).float().to(self.device)
        was_training = self.policy.training
        self.policy.eval()
        _sampled, value = self.policy.sample(s, deterministic=True)
        self.policy.train(was_training)
        return value.cpu().numpy().reshape(-1)

    # ------------------------------------------------------------------
    def record(
        self,
        state: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        uncertainty: float,
    ) -> None:
        """Append one transition to the rollout buffer."""
        self.buffer.add(
            state, action, log_prob, value, reward, done, uncertainty
        )

    # ------------------------------------------------------------------
    def compute_gae(self, last_value: float) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised Generalised Advantage Estimate.

        ``last_value`` is V(s_T+1) — used to bootstrap the final advantage
        when the episode did not terminate.
        """
        rewards = np.asarray(self.buffer.rewards, dtype=np.float32)
        values = np.asarray([*self.buffer.values, last_value], dtype=np.float32)
        dones = np.asarray(self.buffer.dones, dtype=np.float32)

        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = (
                rewards[t]
                + self.config.gamma * values[t + 1] * (1.0 - dones[t])
                - values[t]
            )
            gae = (
                delta
                + self.config.gamma
                * self.config.gae_lambda
                * (1.0 - dones[t])
                * gae
            )
            advantages[t] = gae
        returns = advantages + values[:-1]
        return advantages, returns

    # ------------------------------------------------------------------
    def update(self, last_value: float = 0.0) -> dict[str, Any]:
        """Run ``epochs_per_update`` epochs of PPO over the buffer.

        Single-trajectory path: GAE over the flat buffer (episode boundaries
        handled by the ``done`` mask), then the shared :meth:`_optimize`.
        Returns a dict of mean metrics for logging.
        """
        if len(self.buffer) < self.config.batch_size:
            return {"skipped": True, "reason": "buffer < batch_size"}

        advantages, returns = self.compute_gae(last_value)
        states = (
            torch.from_numpy(np.stack(self.buffer.states))
            .float()
            .to(self.device)
        )
        actions = (
            torch.from_numpy(np.stack(self.buffer.actions))
            .float()
            .to(self.device)
        )
        old_log_probs = torch.tensor(
            self.buffer.log_probs, dtype=torch.float32, device=self.device
        )
        old_values = torch.tensor(
            self.buffer.values, dtype=torch.float32, device=self.device
        )
        adv_t = torch.from_numpy(advantages).to(self.device)
        ret_t = torch.from_numpy(returns).to(self.device)

        metrics = self._optimize(
            states, actions, old_log_probs, old_values, adv_t, ret_t
        )
        self.buffer.clear()
        return metrics

    # ------------------------------------------------------------------
    def _compute_gae_vec(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """GAE for ``N`` parallel environments collected over ``T`` steps.

        ``rewards``/``values``/``dones`` are ``(T, N)``; ``last_values`` is
        ``(N,)`` — the bootstrap value of each env's state *after* the last
        collected step. Advantages are accumulated independently per column
        (per env), with the ``done`` mask cutting the bootstrap at episode
        boundaries (auto-reset envs start a fresh trajectory there).
        """
        t_steps, n_envs = rewards.shape
        advantages = np.zeros((t_steps, n_envs), dtype=np.float32)
        gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(t_steps)):
            v_next = values[t + 1] if t + 1 < t_steps else last_values
            nonterminal = 1.0 - dones[t]
            delta = (
                rewards[t]
                + self.config.gamma * v_next * nonterminal
                - values[t]
            )
            gae = (
                delta
                + self.config.gamma * self.config.gae_lambda * nonterminal * gae
            )
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    # ------------------------------------------------------------------
    def update_from_rollout(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        last_values: np.ndarray,
    ) -> dict[str, Any]:
        """PPO update from a vectorized ``(T, N, …)`` rollout.

        Parallel counterpart of :meth:`update`: ``N`` environments stepped for
        ``T`` steps, batched through ``act_batch``. GAE is computed per-env
        (:meth:`_compute_gae_vec`), then all ``T·N`` transitions are flattened
        into one minibatched PPO update (:meth:`_optimize`) — which is what
        keeps the GPU busy versus the single-env, batch-1 path.

        Shapes: ``states`` ``(T, N, D)``; ``actions`` ``(T, N, A)``;
        ``log_probs``/``values``/``rewards``/``dones`` ``(T, N)``;
        ``last_values`` ``(N,)``.
        """
        t_steps, n_envs = rewards.shape
        total = t_steps * n_envs
        if total < self.config.batch_size:
            return {"skipped": True, "reason": "rollout < batch_size"}

        advantages, returns = self._compute_gae_vec(
            rewards, values, dones, last_values
        )
        state_dim = states.shape[-1]
        action_dim = actions.shape[-1]
        states_t = (
            torch.from_numpy(states.reshape(total, state_dim))
            .float()
            .to(self.device)
        )
        actions_t = (
            torch.from_numpy(actions.reshape(total, action_dim))
            .float()
            .to(self.device)
        )
        old_log_probs = (
            torch.from_numpy(log_probs.reshape(total)).float().to(self.device)
        )
        old_values = (
            torch.from_numpy(values.reshape(total)).float().to(self.device)
        )
        adv_t = (
            torch.from_numpy(advantages.reshape(total)).float().to(self.device)
        )
        ret_t = torch.from_numpy(returns.reshape(total)).float().to(self.device)
        return self._optimize(
            states_t, actions_t, old_log_probs, old_values, adv_t, ret_t
        )

    # ------------------------------------------------------------------
    def _optimize(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        old_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
    ) -> dict[str, Any]:
        """Shared clipped-PPO inner loop over flat ``(B, …)`` tensors.

        Used by both :meth:`update` (single trajectory) and
        :meth:`update_from_rollout` (vectorized). Inputs are already on
        ``self.device``; advantages are normalised here. Does not touch the
        rollout buffer.
        """
        # Per-batch advantage normalisation: improves stability (Engstrom et al.)
        advantages = (advantages - advantages.mean()) / (
            advantages.std() + 1e-8
        )

        n = states.shape[0]
        metrics: dict[str, Any] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "kl": 0.0,
            "n_updates": 0,
            "early_stopped_at_epoch": -1,
        }

        self.policy.train()
        for epoch in range(self.config.epochs_per_update):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, self.config.batch_size):
                b = idx[start : start + self.config.batch_size]

                new_lp, ent, new_val = self.policy.evaluate_actions(
                    states[b], actions[b]
                )
                ratio = (new_lp - old_log_probs[b]).exp()

                # --- Clipped policy objective ---
                surr1 = ratio * advantages[b]
                surr2 = (
                    ratio.clamp(
                        1.0 - self.config.clip_range,
                        1.0 + self.config.clip_range,
                    )
                    * advantages[b]
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # --- Clipped value loss ---
                v_clip = old_values[b] + (new_val - old_values[b]).clamp(
                    -self.config.clip_range_vf,
                    self.config.clip_range_vf,
                )
                v_loss_unclipped = (new_val - returns[b]).pow(2)
                v_loss_clipped = (v_clip - returns[b]).pow(2)
                value_loss = (
                    0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                )

                # --- Entropy bonus ---
                entropy_loss = -ent.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += ent.mean().item()
                metrics["n_updates"] += 1

            # --- Early stop on KL divergence ---
            # Measure the KL with dropout OFF: the gradient steps above use MC
            # dropout (the agent's epistemic design), but evaluating the KL under
            # dropout compares a single stochastic mask against the rollout's
            # MC-averaged log-probs, which inflates the estimate with sampling
            # noise and trips the trust region spuriously (every update bailing
            # at epoch 0). eval() gives the deterministic log-prob, so the early
            # stop reflects *actual* policy change. Only the diagnostic uses
            # eval; the optimisation stays MC-dropout.
            was_training = self.policy.training
            self.policy.eval()
            with torch.no_grad():
                new_lp_full, _, _ = self.policy.evaluate_actions(
                    states, actions
                )
                approx_kl = (old_log_probs - new_lp_full).mean().item()
            self.policy.train(was_training)
            metrics["kl"] = approx_kl
            if approx_kl > 1.5 * self.config.target_kl:
                logger.warning(
                    f"PPO update early-stopped at epoch {epoch}: "
                    f"approx KL = {approx_kl:.4f} > 1.5 * target ({self.config.target_kl})"
                )
                metrics["early_stopped_at_epoch"] = epoch
                break

        # Mean over batches
        n_upd = max(metrics["n_updates"], 1)
        for k in ("policy_loss", "value_loss", "entropy"):
            metrics[k] /= n_upd
        return metrics
