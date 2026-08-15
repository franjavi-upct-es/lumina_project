"""Walk-forward champion-challenger evolution in an isolated sandbox.

The production champion is immutable. A challenger learns only from outcomes
that have already matured, is evaluated on a separate scenario battery, and is
saved only under the sandbox artifact directory. Promotion is advisory and
fails closed when any safety or regression gate is not satisfied.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent
from backend.cognition.agent.uncertainty_gate import (
    UncertaintyGate,
    UncertaintyGateConfig,
)
from backend.config.constants import ACTION_DIM
from backend.simulation.environments.base_env import LuminaTradingEnv
from backend.simulation.sandbox.scenarios import (
    FrozenEpisodeGenerator,
    SandboxScenario,
)


@dataclass(slots=True)
class EvolutionConfig:
    """Conservative online-to-offline challenger update and promotion limits."""

    update_interval: int = 32
    label_horizon: int = 5
    replay_capacity: int = 512
    min_replay_samples: int = 32
    update_epochs: int = 2
    batch_size: int = 64
    learning_rate: float = 1e-5
    champion_anchor_coef: float = 2.0
    parameter_anchor_coef: float = 1e-3
    max_grad_norm: float = 0.25
    mc_samples: int = 5
    min_evaluation_scenarios: int = 6
    min_total_trades: int = 1
    max_drawdown: float = 0.20
    max_parameter_drift: float = 0.10
    max_action_drift: float = 0.25
    max_scenario_return_regression: float = 0.02
    min_median_return_delta: float = 0.0

    def __post_init__(self) -> None:
        positive = {
            "update_interval": self.update_interval,
            "label_horizon": self.label_horizon,
            "replay_capacity": self.replay_capacity,
            "min_replay_samples": self.min_replay_samples,
            "update_epochs": self.update_epochs,
            "batch_size": self.batch_size,
            "mc_samples": self.mc_samples,
            "min_evaluation_scenarios": self.min_evaluation_scenarios,
            "min_total_trades": self.min_total_trades,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.min_replay_samples > self.replay_capacity:
            raise ValueError("min_replay_samples cannot exceed replay_capacity")


@dataclass(slots=True)
class EvaluationMetrics:
    """Comparable performance and safety metrics for one scenario."""

    scenario: str
    total_return: float
    max_drawdown: float
    annualized_sharpe: float
    trades: int
    agent_veto_rate: float
    safety_veto_rate: float
    terminated_by_drawdown: bool
    finite: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PromotionDecision:
    """Advisory result; it never mutates the served checkpoint."""

    eligible: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvolutionResult:
    """Complete audit record for one isolated challenger run."""

    champion_fingerprint: str
    challenger_fingerprint: str
    relative_parameter_drift: float
    mean_action_drift: float
    trace: list[dict[str, Any]]
    champion_metrics: list[EvaluationMetrics]
    challenger_metrics: list[EvaluationMetrics]
    promotion: PromotionDecision

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion_fingerprint": self.champion_fingerprint,
            "challenger_fingerprint": self.challenger_fingerprint,
            "relative_parameter_drift": self.relative_parameter_drift,
            "mean_action_drift": self.mean_action_drift,
            "trace": self.trace,
            "champion_metrics": [
                item.to_dict() for item in self.champion_metrics
            ],
            "challenger_metrics": [
                item.to_dict() for item in self.challenger_metrics
            ],
            "promotion": self.promotion.to_dict(),
        }


class ConservativeChallengerUpdater:
    """Fit matured labels while distilling the frozen champion behavior."""

    def __init__(
        self,
        challenger: PolicyNetwork,
        champion: PolicyNetwork,
        config: EvolutionConfig,
        device: str,
    ) -> None:
        self.challenger = challenger
        self.champion = copy.deepcopy(champion).to(device).eval()
        self.config = config
        self.device = device
        self._reference_parameters = {
            name: param.detach().clone().to(device)
            for name, param in self.champion.named_parameters()
        }
        self._optimizer = torch.optim.AdamW(
            self.challenger.parameters(),
            lr=config.learning_rate,
            weight_decay=1e-5,
        )

    def fit(self, states: np.ndarray, targets: np.ndarray) -> float:
        """Apply a small anchored update and return mean training loss."""

        if len(states) < self.config.min_replay_samples:
            return float("nan")
        state_t = torch.from_numpy(np.ascontiguousarray(states)).float()
        target_t = (
            torch.from_numpy(np.ascontiguousarray(targets))
            .float()
            .clamp(-0.999, 0.999)
        )
        n = len(state_t)
        losses: list[float] = []
        was_training = self.challenger.training
        self.challenger.eval()
        for _ in range(self.config.update_epochs):
            for start in range(0, n, self.config.batch_size):
                index = torch.arange(
                    start,
                    min(start + self.config.batch_size, n),
                )
                state_b = state_t[index].to(self.device)
                target_b = target_t[index].to(self.device)
                log_prob, _entropy, _value = self.challenger.evaluate_actions(
                    state_b, target_b
                )
                candidate, _ = self.challenger.sample(
                    state_b, deterministic=True
                )
                with torch.no_grad():
                    reference, _ = self.champion.sample(
                        state_b, deterministic=True
                    )
                behavior_anchor = F.mse_loss(candidate.action, reference.action)
                parameter_anchor = torch.zeros((), device=self.device)
                for name, param in self.challenger.named_parameters():
                    parameter_anchor = (
                        parameter_anchor
                        + (param - self._reference_parameters[name])
                        .pow(2)
                        .mean()
                    )
                loss = (
                    -log_prob.mean()
                    + self.config.champion_anchor_coef * behavior_anchor
                    + self.config.parameter_anchor_coef * parameter_anchor
                )
                self._optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.challenger.parameters(),
                    self.config.max_grad_norm,
                )
                self._optimizer.step()
                losses.append(float(loss.detach().cpu()))
        self.challenger.train(was_training)
        return float(np.mean(losses)) if losses else float("nan")


class EvolutionSandbox:
    """Process a stream, evolve a challenger, and apply fail-closed gates."""

    def __init__(
        self,
        champion_policy: PolicyNetwork,
        *,
        config: EvolutionConfig | None = None,
        device: str = "cpu",
        seed: int = 7,
    ) -> None:
        self.config = config or EvolutionConfig()
        self.device = device
        self.seed = int(seed)
        self.champion = copy.deepcopy(champion_policy).to(device).eval()
        self.challenger = copy.deepcopy(champion_policy).to(device).eval()
        self._updater = ConservativeChallengerUpdater(
            self.challenger,
            self.champion,
            self.config,
            device,
        )

    def run(
        self,
        training_scenario: SandboxScenario,
        evaluation_scenarios: list[SandboxScenario],
    ) -> EvolutionResult:
        """Run causal adaptation, then compare on an unseen scenario battery."""

        torch.manual_seed(self.seed)
        env = LuminaTradingEnv(
            FrozenEpisodeGenerator(training_scenario.episode),
            training_scenario.env_config(safety_mode="veto"),
        )
        agent = self._agent(self.challenger)
        obs, _ = env.reset(seed=self.seed)
        prices = np.asarray(
            training_scenario.episode["prices"], dtype=np.float64
        )
        timestamps = np.asarray(training_scenario.episode["timestamps"])
        volatility = np.asarray(
            training_scenario.episode["volatility"], dtype=np.float64
        )

        observed_states: list[np.ndarray] = []
        replay_states: list[np.ndarray] = []
        replay_targets: list[np.ndarray] = []
        uncertainty_window: list[float] = []
        trace: list[dict[str, Any]] = []
        generation = 0
        agent_vetoes = 0
        safety_vetoes = 0
        terminated = truncated = False

        while not (terminated or truncated):
            step = len(observed_states)
            action, _lp, _value, uncertainty, agent_vetoed = agent.act(
                obs, deterministic=True
            )
            observed_states.append(obs.copy())
            obs, _reward, terminated, truncated, info = env.step(action)
            uncertainty_window.append(float(uncertainty))
            agent_vetoes += int(agent_vetoed)
            safety_vetoes += int(bool(info.get("vetoed")))

            matured_index = step + 1 - self.config.label_horizon
            if matured_index >= 0:
                replay_states.append(observed_states[matured_index])
                replay_targets.append(
                    self._matured_target(
                        prices,
                        volatility,
                        matured_index,
                        self.config.label_horizon,
                    )
                )

            should_update = (
                (step + 1) % self.config.update_interval == 0
                or terminated
                or truncated
            )
            if should_update and (
                len(replay_states) >= self.config.min_replay_samples
            ):
                generation += 1
                state_batch = np.asarray(
                    replay_states[-self.config.replay_capacity :],
                    dtype=np.float32,
                )
                target_batch = np.asarray(
                    replay_targets[-self.config.replay_capacity :],
                    dtype=np.float32,
                )
                update_loss = self._updater.fit(state_batch, target_batch)
                current_step = min(step + 1, len(timestamps) - 1)
                trace.append(
                    {
                        "generation": generation,
                        "processed_steps": step + 1,
                        "timestamp": str(timestamps[current_step]),
                        "matured_labels": len(replay_states),
                        "replay_samples": len(state_batch),
                        "update_loss": update_loss,
                        "equity": float(info["equity"]),
                        "drawdown": float(info["drawdown"]),
                        "mean_epistemic_uncertainty": float(
                            np.mean(uncertainty_window)
                        ),
                        "agent_veto_rate": agent_vetoes / (step + 1),
                        "safety_veto_rate": safety_vetoes / (step + 1),
                        "relative_parameter_drift": _relative_parameter_drift(
                            self.champion, self.challenger
                        ),
                        "challenger_fingerprint": _policy_fingerprint(
                            self.challenger
                        ),
                    }
                )
                uncertainty_window.clear()

        champion_metrics = [
            self.evaluate(self.champion, scenario, seed=self.seed + i)
            for i, scenario in enumerate(evaluation_scenarios)
        ]
        challenger_metrics = [
            self.evaluate(self.challenger, scenario, seed=self.seed + i)
            for i, scenario in enumerate(evaluation_scenarios)
        ]
        parameter_drift = _relative_parameter_drift(
            self.champion, self.challenger
        )
        action_drift = self._mean_action_drift(evaluation_scenarios)
        promotion = self._promotion_decision(
            champion_metrics,
            challenger_metrics,
            parameter_drift,
            action_drift,
        )
        return EvolutionResult(
            champion_fingerprint=_policy_fingerprint(self.champion),
            challenger_fingerprint=_policy_fingerprint(self.challenger),
            relative_parameter_drift=parameter_drift,
            mean_action_drift=action_drift,
            trace=trace,
            champion_metrics=champion_metrics,
            challenger_metrics=challenger_metrics,
            promotion=promotion,
        )

    def evaluate(
        self,
        policy: PolicyNetwork,
        scenario: SandboxScenario,
        *,
        seed: int,
    ) -> EvaluationMetrics:
        """Evaluate a policy with both uncertainty and hard-safety vetoes."""

        torch.manual_seed(seed)
        eval_policy = copy.deepcopy(policy).to(self.device).eval()
        agent = self._agent(eval_policy)
        env = LuminaTradingEnv(
            FrozenEpisodeGenerator(scenario.episode),
            scenario.env_config(safety_mode="veto"),
        )
        obs, _ = env.reset(seed=seed)
        initial = env.config.initial_capital
        equity = [initial]
        agent_vetoes = 0
        safety_vetoes = 0
        steps = 0
        terminated = truncated = False
        info: dict[str, Any] = {"n_trades": 0}
        while not (terminated or truncated):
            action, _lp, _value, _uncertainty, agent_vetoed = agent.act(
                obs, deterministic=True
            )
            obs, _reward, terminated, truncated, info = env.step(action)
            equity.append(float(info["equity"]))
            agent_vetoes += int(agent_vetoed)
            safety_vetoes += int(bool(info.get("vetoed")))
            steps += 1

        curve = np.asarray(equity, dtype=np.float64)
        returns = np.diff(curve) / np.maximum(curve[:-1], 1e-9)
        peaks = np.maximum.accumulate(curve)
        max_drawdown = float(np.max(1.0 - curve / np.maximum(peaks, 1e-9)))
        std = float(np.std(returns))
        sharpe = (
            float(np.mean(returns) / (std + 1e-12) * math.sqrt(252.0))
            if returns.size
            else 0.0
        )
        values = np.asarray(
            [curve[-1], max_drawdown, sharpe],
            dtype=np.float64,
        )
        return EvaluationMetrics(
            scenario=scenario.kind.value,
            total_return=float(curve[-1] / initial - 1.0),
            max_drawdown=max_drawdown,
            annualized_sharpe=sharpe,
            trades=int(info.get("n_trades", 0)),
            agent_veto_rate=agent_vetoes / max(steps, 1),
            safety_veto_rate=safety_vetoes / max(steps, 1),
            terminated_by_drawdown=bool(terminated),
            finite=bool(np.isfinite(values).all()),
        )

    def save(self, result: EvolutionResult, output_dir: Path) -> None:
        """Persist audit artifacts without touching the production model."""

        output_dir.mkdir(parents=True, exist_ok=True)
        payload = result.to_dict()
        (output_dir / "report.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
        with (output_dir / "evolution.jsonl").open("w") as handle:
            for item in result.trace:
                handle.write(json.dumps(item, allow_nan=False) + "\n")
        torch.save(
            self.challenger.state_dict(),
            output_dir / "challenger.pt",
        )
        (output_dir / "promotion_decision.json").write_text(
            json.dumps(result.promotion.to_dict(), indent=2) + "\n"
        )

    def _agent(self, policy: PolicyNetwork) -> PPOAgent:
        gate = UncertaintyGate(
            UncertaintyGateConfig(
                warmup_steps=0,
                rolling_window=max(2, self.config.mc_samples),
            )
        )
        return PPOAgent(
            policy=policy,
            uncertainty_gate=gate,
            device=self.device,
            mc_samples=self.config.mc_samples,
        )

    @staticmethod
    def _matured_target(
        prices: np.ndarray,
        volatility: np.ndarray,
        index: int,
        horizon: int,
    ) -> np.ndarray:
        end = min(index + horizon, len(prices) - 1)
        realized_return = prices[end] / max(prices[index], 1e-9) - 1.0
        realized_vol = float(np.mean(volatility[index : end + 1]))
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        if abs(realized_return) < 5e-4:
            action[0] = 0.0
            action[2] = -1.0
            return action
        action[0] = float(np.sign(realized_return))
        risk_units = abs(realized_return) / max(
            realized_vol * math.sqrt(max(horizon, 1)),
            1e-4,
        )
        size_fraction = float(np.clip(0.10 * risk_units, 0.05, 0.50))
        action[1] = -0.5
        action[2] = 2.0 * size_fraction - 1.0
        action[3] = float(np.clip(realized_vol / 0.05 - 0.5, -1.0, 1.0))
        return action

    @torch.no_grad()
    def _mean_action_drift(
        self,
        scenarios: list[SandboxScenario],
    ) -> float:
        states: list[np.ndarray] = []
        for scenario in scenarios:
            market = np.asarray(
                scenario.episode["market_states"], dtype=np.float32
            )
            sample_index = np.linspace(
                0,
                len(market) - 1,
                min(32, len(market)),
                dtype=int,
            )
            portfolio = np.zeros((len(sample_index), 4), dtype=np.float32)
            portfolio[:, 1] = 1.0
            portfolio[:, 3] = sample_index / max(len(market) - 1, 1)
            states.append(
                np.concatenate([market[sample_index], portfolio], axis=1)
            )
        if not states:
            return float("inf")
        state_t = torch.from_numpy(np.concatenate(states)).to(self.device)
        self.champion.eval()
        self.challenger.eval()
        champion_action, _ = self.champion.sample(state_t, deterministic=True)
        challenger_action, _ = self.challenger.sample(
            state_t, deterministic=True
        )
        drift = torch.linalg.vector_norm(
            challenger_action.action - champion_action.action,
            dim=1,
        )
        return float(drift.mean().cpu())

    def _promotion_decision(
        self,
        champion: list[EvaluationMetrics],
        challenger: list[EvaluationMetrics],
        parameter_drift: float,
        action_drift: float,
    ) -> PromotionDecision:
        reasons: list[str] = []
        if not challenger:
            reasons.append("no evaluation scenarios were supplied")
            return PromotionDecision(False, reasons)
        if len(challenger) < self.config.min_evaluation_scenarios:
            reasons.append(
                f"only {len(challenger)} evaluation scenarios; "
                f"{self.config.min_evaluation_scenarios} are required"
            )
        if len(champion) != len(challenger):
            reasons.append(
                "champion and challenger evaluation scenario counts differ"
            )
        total_trades = sum(item.trades for item in challenger)
        if total_trades < self.config.min_total_trades:
            reasons.append(
                f"challenger executed {total_trades} trades; "
                f"{self.config.min_total_trades} are required"
            )
        if not all(item.finite for item in challenger):
            reasons.append("challenger produced non-finite evaluation metrics")
        if parameter_drift > self.config.max_parameter_drift:
            reasons.append(
                f"parameter drift {parameter_drift:.4f} exceeds "
                f"{self.config.max_parameter_drift:.4f}"
            )
        if action_drift > self.config.max_action_drift:
            reasons.append(
                f"action drift {action_drift:.4f} exceeds "
                f"{self.config.max_action_drift:.4f}"
            )

        champion_by_name = {item.scenario: item for item in champion}
        for candidate in challenger:
            baseline = champion_by_name.get(candidate.scenario)
            if candidate.terminated_by_drawdown:
                reasons.append(f"{candidate.scenario}: terminated on drawdown")
            if candidate.max_drawdown > self.config.max_drawdown:
                reasons.append(
                    f"{candidate.scenario}: drawdown "
                    f"{candidate.max_drawdown:.2%} exceeds "
                    f"{self.config.max_drawdown:.2%}"
                )
            if baseline is not None and (
                candidate.total_return
                < baseline.total_return
                - self.config.max_scenario_return_regression
            ):
                reasons.append(
                    f"{candidate.scenario}: return regressed from "
                    f"{baseline.total_return:.2%} to "
                    f"{candidate.total_return:.2%}"
                )

        champion_median = float(
            np.median([item.total_return for item in champion])
        )
        challenger_median = float(
            np.median([item.total_return for item in challenger])
        )
        median_delta = challenger_median - champion_median
        if median_delta < self.config.min_median_return_delta:
            reasons.append(
                f"median return delta {median_delta:.2%} is below "
                f"{self.config.min_median_return_delta:.2%}"
            )
        return PromotionDecision(eligible=not reasons, reasons=reasons)


def _policy_fingerprint(policy: PolicyNetwork) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _relative_parameter_drift(
    champion: PolicyNetwork,
    challenger: PolicyNetwork,
) -> float:
    numerator = 0.0
    denominator = 0.0
    challenger_state = challenger.state_dict()
    for name, reference in champion.state_dict().items():
        ref = reference.detach().double().cpu()
        candidate = challenger_state[name].detach().double().cpu()
        numerator += float((candidate - ref).pow(2).sum())
        denominator += float(ref.pow(2).sum())
    return math.sqrt(numerator / max(denominator, 1e-18))
