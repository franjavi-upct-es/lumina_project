"""Unit tests for the Spartan curriculum orchestrator.

Two layers:

* **Gate logic** — with lightweight stubs (no RL), assert each acceptance
  gate and the new served-vs-best degradation guard raise as designed.
* **End-to-end smoke** — a tiny real run (BC → DR → Sharpe on CPU/synthetic)
  that asserts all four checkpoints are written and, critically, that
  ``final.pt`` is byte-equal to ``best_sharpe.pt``. This is the regression
  that previously shipped a degraded model.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

import backend.cognition.training.curriculum as curriculum_mod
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
from backend.cognition.training.trainer import _build_expert_trajectories
from backend.config.constants import NEXUS_OUTPUT_DIM
from backend.simulation.environments.base_env import EnvConfig, LuminaTradingEnv
from backend.simulation.generators.adversarial import AdversarialGenerator
from backend.simulation.generators.synthetic_data import (
    SyntheticEpisodeGenerator,
)

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


@pytest.fixture(autouse=True)
def _silence_mlflow(monkeypatch):
    """Neutralise MLflow so tests need no tracking store."""
    monkeypatch.setattr(
        curriculum_mod.mlflow, "set_experiment", lambda *a, **k: None
    )
    monkeypatch.setattr(
        curriculum_mod.mlflow,
        "start_run",
        lambda *a, **k: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        curriculum_mod.mlflow, "log_metrics", lambda *a, **k: None
    )
    monkeypatch.setattr(
        curriculum_mod.mlflow, "log_metric", lambda *a, **k: None
    )
    monkeypatch.setattr(
        curriculum_mod.mlflow, "log_artifact", lambda *a, **k: None
    )


# --------------------------------------------------------------------------- #
# Gate-logic tests (stubbed stages)                                           #
# --------------------------------------------------------------------------- #
class _StubBC:
    def __init__(self, accuracy: float):
        self._acc = accuracy

    def fit(self, _policy, epochs: int):
        return {"accuracy": self._acc, "val_loss": 0.1}


class _StubDR:
    def __init__(self, mean_reward: float):
        self._r = mean_reward

    def run(self, _agent, episodes: int):
        return {"mean_reward": self._r, "std_reward": 1.0}


class _StubSharpe:
    def __init__(self, served: float, best: float):
        self._served = served
        self._best = best

    def run(self, _agent, episodes: int):
        return {
            "served_oos": self._served,
            "best_oos": self._best,
            "best_oos_raw": self._best / 313.0,
            "early_stopped": 0.0,
            "n_episodes_run": float(episodes),
        }


def _curriculum(tmp_path, **cfg_overrides):
    cfg = CurriculumConfig(checkpoint_dir=tmp_path, **cfg_overrides)
    # Stub agent: only ``.policy`` is touched (passed to the stub BC trainer).
    cur = SpartanCurriculum(agent=SimpleNamespace(policy=None), config=cfg)
    # _save touches agent.policy; stub it out for gate-logic tests.
    cur._save = lambda *_a, **_k: None  # type: ignore[method-assign]
    return cur


def test_all_gates_pass(tmp_path):
    cur = _curriculum(tmp_path)
    metrics = cur.run(
        _StubBC(0.9), _StubDR(-0.5), _StubSharpe(served=50.0, best=50.0)
    )
    assert metrics["bc_accuracy"] == 0.9
    assert metrics["sharpe_served_oos"] == 50.0


def test_bc_gate_failure_raises(tmp_path):
    cur = _curriculum(tmp_path)
    with pytest.raises(RuntimeError, match="BC gate failed"):
        cur.run(_StubBC(0.10), _StubDR(-0.5), _StubSharpe(50.0, 50.0))


def test_dr_gate_failure_raises(tmp_path):
    cur = _curriculum(tmp_path)
    with pytest.raises(RuntimeError, match="DR gate failed"):
        cur.run(_StubBC(0.9), _StubDR(-1000.0), _StubSharpe(50.0, 50.0))


def test_sharpe_gate_failure_raises(tmp_path):
    cur = _curriculum(tmp_path)
    with pytest.raises(RuntimeError, match="Sharpe gate failed"):
        cur.run(_StubBC(0.9), _StubDR(-0.5), _StubSharpe(served=0.5, best=0.5))


def test_degradation_guard_raises(tmp_path):
    """Served policy far below best ⇒ the best-restore regressed ⇒ hard fail."""
    cur = _curriculum(tmp_path)
    with pytest.raises(RuntimeError, match="degraded vs best"):
        cur.run(
            _StubBC(0.9), _StubDR(-0.5), _StubSharpe(served=-10.0, best=50.0)
        )


# --------------------------------------------------------------------------- #
# End-to-end smoke (tiny real run)                                            #
# --------------------------------------------------------------------------- #
def test_curriculum_smoke_serves_best_checkpoint(tmp_path):
    expert_states, expert_actions = _build_expert_trajectories(n_samples=256)
    state_dim = expert_states.shape[1]

    policy = PolicyNetwork(state_dim=state_dim, distribution="gaussian")
    gate = UncertaintyGate(UncertaintyGateConfig())
    agent = PPOAgent(policy, gate, PPOConfig(), device="cpu")

    clean_gen = SyntheticEpisodeGenerator(n_steps=24, process="jump_diffusion")
    adv_gen = AdversarialGenerator(clean_gen)
    env = LuminaTradingEnv(clean_gen, EnvConfig())

    bc = BehavioralCloningTrainer(expert_states, expert_actions, device="cpu")
    dr = DomainRandomizationRunner(env, clean_gen, adv_gen, DRConfig())
    sharpe = SharpeOptimizer(
        env,
        clean_gen,
        SharpeOptimizerConfig(
            eval_every_n_episodes=2,
            eval_episodes=2,
            patience=100,  # don't early-stop in this short smoke
            min_episodes=0,
            checkpoint_path=tmp_path / "best_sharpe.pt",
        ),
    )
    # Loose gates: the smoke validates *mechanics*, not synthetic thresholds.
    cur = SpartanCurriculum(
        agent,
        CurriculumConfig(
            checkpoint_dir=tmp_path,
            bc_epochs=1,
            dr_episodes=2,
            sharpe_episodes=4,
            bc_min_accuracy=0.0,
            dr_min_mean_reward=-1e9,
            sharpe_min_oos=-1e9,
            sharpe_degradation_abs_tol=1e9,
        ),
    )

    metrics = cur.run(bc, dr, sharpe)

    for name in ("bc.pt", "dr.pt", "final.pt", "best_sharpe.pt"):
        assert (tmp_path / name).is_file(), f"missing checkpoint {name}"

    final = torch.load(
        tmp_path / "final.pt", map_location="cpu", weights_only=True
    )
    best = torch.load(
        tmp_path / "best_sharpe.pt", map_location="cpu", weights_only=True
    )
    assert final.keys() == best.keys()
    assert all(torch.equal(final[k], best[k]) for k in final), (
        "final.pt must equal best_sharpe.pt"
    )
    # Served policy is the best one (deterministic, seeded eval).
    assert metrics["sharpe_served_oos"] == pytest.approx(
        metrics["sharpe_best_oos"], abs=1e-6
    )
