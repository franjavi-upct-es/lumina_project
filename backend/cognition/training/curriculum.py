# backend/cognition/training/curriculum.py
"""Spartan Curriculum: BC -> Domain Randomization -> Sharpe optimization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import mlflow
from loguru import logger

from backend.cognition.agent.ppo_agent import PPOAgent


class Stage(StrEnum):
    BEHAVIORAL_CLONING = "bc"
    DOMAIN_RANDOMIZATION = "dr"
    SHARPE_OPTIMIZATION = "sharpe"


@dataclass
class CurriculumConfig:
    bc_epochs: int = 20
    bc_min_accuracy: float = 0.70
    """Min BC validation accuracy. Healthy synthetic runs reach ~0.89-0.91;
    a broken run scored ~0.21. 0.70 gives margin on both sides."""
    dr_episodes: int = 500
    dr_min_mean_reward: float = -5.0
    """Min rolling mean episode reward after DR. Healthy synthetic runs sit
    near -0.5..-1.0 (reward is shaped, not raw PnL); a collapse is far more
    negative. -5.0 rejects collapse while passing healthy runs."""
    sharpe_episodes: int = 1000
    sharpe_min_oos: float = 1.0
    """Min annualised *out-of-sample* Sharpe of the *served* policy. Honours
    the long-documented '≥ 1.0' acceptance bar. Healthy synthetic runs reach
    tens; a degraded run scored ~-10."""
    sharpe_degradation_rel_tol: float = 0.10
    sharpe_degradation_abs_tol: float = 0.5
    """Tolerance for the 'served ≈ best' invariant. The served policy is the
    restored best checkpoint, so served_oos should equal best_oos up to eval
    nondeterminism. A large gap means the best-restore regressed."""
    checkpoint_dir: Path = Path("models/agent")


class SpartanCurriculum:
    def __init__(
        self, agent: PPOAgent, config: CurriculumConfig = CurriculumConfig()
    ):
        self.agent = agent
        self.config = config
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.current_stage = Stage.BEHAVIORAL_CLONING

    def run(self, bc_trainer, dr_runner, sharpe_optimizer) -> dict[str, float]:
        """Run the three-stage curriculum end-to-end.

        Returns a flat metrics dict (used by the caller for the run
        manifest). Raises ``RuntimeError`` if any acceptance gate fails.
        """
        mlflow.set_experiment("spartan_curriculum")
        with mlflow.start_run():
            logger.info("=== STAGE 1: Behavioral Cloning ===")
            bc_metrics = bc_trainer.fit(
                self.agent.policy, epochs=self.config.bc_epochs
            )
            mlflow.log_metrics({f"bc_{k}": v for k, v in bc_metrics.items()})
            if bc_metrics["accuracy"] < self.config.bc_min_accuracy:
                raise RuntimeError(
                    f"BC gate failed: {bc_metrics['accuracy']:.3f} < {self.config.bc_min_accuracy}"
                )
            self._save("bc.pt")

            logger.info("=== STAGE 2: Domain Randomization ===")
            self.current_stage = Stage.DOMAIN_RANDOMIZATION
            dr_metrics = dr_runner.run(
                self.agent, episodes=self.config.dr_episodes
            )
            mlflow.log_metrics({f"dr_{k}": v for k, v in dr_metrics.items()})
            if dr_metrics["mean_reward"] < self.config.dr_min_mean_reward:
                raise RuntimeError(
                    f"DR gate failed: mean_reward={dr_metrics['mean_reward']:.2f} "
                    f"< {self.config.dr_min_mean_reward}"
                )
            self._save("dr.pt")

            logger.info("=== STAGE 3: Sharpe Optimization ===")
            self.current_stage = Stage.SHARPE_OPTIMIZATION
            # The optimizer restores its best checkpoint into the agent, so
            # the policy we save below is the best one — not the last.
            sh_metrics = sharpe_optimizer.run(
                self.agent, episodes=self.config.sharpe_episodes
            )
            mlflow.log_metrics(
                {f"sharpe_{k}": v for k, v in sh_metrics.items()}
            )

            served = sh_metrics["served_oos"]
            best = sh_metrics["best_oos"]
            # Degradation guard: the served policy must (approximately) be the
            # best checkpoint. This is the regression that previously shipped a
            # late, degraded policy as final.pt.
            tol = abs(best) * self.config.sharpe_degradation_rel_tol + (
                self.config.sharpe_degradation_abs_tol
            )
            if served < best - tol:
                raise RuntimeError(
                    f"Served policy degraded vs best: served_oos={served:.3f} "
                    f"< best_oos={best:.3f} (tol={tol:.3f}). "
                    "The best-checkpoint restore did not take effect."
                )
            # Acceptance gate on the *served* policy's out-of-sample Sharpe.
            if served < self.config.sharpe_min_oos:
                raise RuntimeError(
                    f"Sharpe gate failed: served_oos={served:.3f} < {self.config.sharpe_min_oos}"
                )
            self._save("final.pt")
            logger.success("Spartan curriculum COMPLETE")

            return {
                "bc_accuracy": float(bc_metrics["accuracy"]),
                "dr_mean_reward": float(dr_metrics["mean_reward"]),
                "sharpe_best_oos": float(best),
                "sharpe_served_oos": float(served),
                "sharpe_best_oos_raw": float(
                    sh_metrics.get("best_oos_raw", 0.0)
                ),
                "sharpe_early_stopped": float(
                    sh_metrics.get("early_stopped", 0.0)
                ),
                "sharpe_episodes_run": float(
                    sh_metrics.get("n_episodes_run", 0.0)
                ),
            }

    def _save(self, fname: str) -> None:
        import torch

        path = self.config.checkpoint_dir / fname
        torch.save(self.agent.policy.state_dict(), path)
        mlflow.log_artifact(str(path))
