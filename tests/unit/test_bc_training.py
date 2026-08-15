"""BC trainer refactor (from_split, regularisation) + evaluation harness."""

from __future__ import annotations

import numpy as np
import torch

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.training.behavioral_cloning import (
    BCRegularizationConfig,
    BehavioralCloningTrainer,
)
from backend.cognition.training.dataset.evaluation import (
    acceptance_gate,
    evaluate_policy,
    flat_baseline_accuracy,
    leave_tickers_out_folds,
    walk_forward_folds,
)
from backend.cognition.training.dataset.loader import (
    LoadedBCDataset,
    leave_tickers_out,
)
from backend.cognition.training.dataset.oracle import MACrossoverOracle
from backend.cognition.training.dataset.schema import STATE_DIM, DatasetManifest


def _toy_dataset(
    n_per: int = 50, tickers=("A", "B", "C"), seed: int = 0
) -> LoadedBCDataset:
    """A learnable dataset: direction = sign(state[:, 0])."""
    rng = np.random.default_rng(seed)
    states, actions, tk, ts = [], [], [], []
    for i, t in enumerate(tickers):
        s = rng.standard_normal((n_per, STATE_DIM)).astype(np.float32)
        a = np.zeros((n_per, 4), np.float32)
        a[:, 0] = np.sign(s[:, 0])  # learnable signal in dim 0
        states.append(s)
        actions.append(a)
        tk += [t] * n_per
        base = np.datetime64(f"{2020 + i}-01-01", "s")
        ts += [base + np.timedelta64(j, "D") for j in range(n_per)]
    return LoadedBCDataset(
        states=np.concatenate(states),
        actions=np.concatenate(actions),
        weights=np.ones(n_per * len(tickers), np.float32),
        tickers=np.array(tk),
        timestamps=np.array(ts, dtype="datetime64[s]"),
        regimes=np.zeros(n_per * len(tickers), np.int64),
        manifest=DatasetManifest(
            encoder_fingerprint="x", oracle=MACrossoverOracle().spec()
        ),
    )


# ------------------------------------------------------------- trainer
def test_from_split_trains_and_reports_per_dimension():
    data = _toy_dataset()
    split = leave_tickers_out(data, ["C"])
    trainer = BehavioralCloningTrainer.from_split(data, split, device="cpu")
    policy = PolicyNetwork(state_dim=STATE_DIM)
    metrics = trainer.fit(policy, epochs=8)
    assert "accuracy" in metrics
    assert {"acc_direction", "acc_urgency", "acc_sizing", "acc_stop"} <= set(
        metrics
    )
    assert metrics["n_val"] == 50  # ticker C held out


def test_entropy_bonus_raises_policy_entropy():
    """The entropy bonus must keep the policy less over-confident."""
    data = _toy_dataset(seed=1)
    s, a = data.states, data.actions

    def _train(entropy_coef: float) -> float:
        torch.manual_seed(0)
        policy = PolicyNetwork(state_dim=STATE_DIM)
        reg = BCRegularizationConfig(entropy_coef=entropy_coef)
        BehavioralCloningTrainer(s, a, device="cpu", reg=reg).fit(
            policy, epochs=12
        )
        policy.eval()
        with torch.no_grad():
            _lp, ent, _v = policy.evaluate_actions(
                torch.from_numpy(s).float(), torch.from_numpy(a).float()
            )
        return float(ent.mean())

    assert _train(entropy_coef=0.1) > _train(entropy_coef=0.0)


def test_regularizers_run_without_error():
    data = _toy_dataset()
    split = leave_tickers_out(data, ["B"])
    reg = BCRegularizationConfig(
        enable_dropout=True,
        input_jitter_std=0.2,
        entropy_coef=0.01,
        weight_decay=1e-3,
    )
    trainer = BehavioralCloningTrainer.from_split(
        data, split, reg=reg, device="cpu"
    )
    metrics = trainer.fit(PolicyNetwork(state_dim=STATE_DIM), epochs=5)
    assert np.isfinite(metrics["val_loss"])


# ------------------------------------------------------------- evaluation
def test_flat_baseline_accuracy():
    actions = np.zeros((100, 4), np.float32)
    actions[:, 0] = (
        1.0  # all directional → flat predictor scores 0 on direction
    )
    all_dims, direction = flat_baseline_accuracy(actions)
    assert direction == 0.0
    assert 0.0 < all_dims < 1.0  # dims 1..3 are flat → matched by baseline


def test_evaluate_policy_beats_baseline_after_training():
    data = _toy_dataset(seed=2)
    split = leave_tickers_out(data, ["C"])
    policy = PolicyNetwork(state_dim=STATE_DIM)
    BehavioralCloningTrainer.from_split(data, split, device="cpu").fit(
        policy, epochs=25
    )

    report = evaluate_policy(
        policy,
        data.states[split.val_idx],
        data.actions[split.val_idx],
        tickers=data.tickers[split.val_idx],
        device="cpu",
    )
    assert "C" in report.per_ticker
    # The signal is learnable, so held-out direction acc should beat flat baseline.
    assert report.direction_accuracy > report.baseline_direction_accuracy
    gate = acceptance_gate(report, min_direction_margin=0.05)
    assert gate.passed, gate.reasons


# ------------------------------------------------------------- folds
def test_leave_tickers_out_folds_are_disjoint():
    data = _toy_dataset()
    folds = leave_tickers_out_folds(data, k=3, seed=0)
    assert len(folds) == 3
    val_tickers = [set(data.tickers[f.val_idx].tolist()) for f in folds]
    union = set().union(*val_tickers)
    assert union == {"A", "B", "C"}
    for i in range(len(val_tickers)):
        for j in range(i + 1, len(val_tickers)):
            assert val_tickers[i].isdisjoint(val_tickers[j])


def test_walk_forward_folds_are_leak_free():
    data = _toy_dataset()
    folds = walk_forward_folds(data, n_folds=2)
    assert len(folds) == 2
    for f in folds:
        assert (
            data.timestamps[f.train_idx].max()
            < data.timestamps[f.val_idx].min()
        )


def test_acceptance_gate_flags_overfit_and_weak_signal():
    from backend.cognition.training.dataset.evaluation import EvalReport

    weak = EvalReport(
        0.5, 0.50, {}, {}, 0.4, 0.49, 100
    )  # direction barely beats baseline
    assert not acceptance_gate(weak, min_direction_margin=0.05).passed

    strong = EvalReport(0.8, 0.80, {}, {}, 0.4, 0.50, 100)
    assert acceptance_gate(strong, min_direction_margin=0.05).passed
    # Train acc far above held-out (gap 0.19 > 0.1) → overfit flag.
    assert not acceptance_gate(
        strong,
        min_direction_margin=0.05,
        max_overfit_gap=0.1,
        train_direction_accuracy=0.99,
    ).passed
