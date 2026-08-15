# scripts/train_bc.py
"""CLI: train + evaluate a BC policy on a versioned dataset.

Two modes:

* **single** (default) — hold out ``--val-tickers`` (or an auto-picked ~20%),
  train the final policy, evaluate on the unseen tickers, apply the acceptance
  gate, save the checkpoint, and record lineage in the registry.
* **cv** (``--cv K``) — K-fold leave-tickers-out cross-validation; gate on the
  mean held-out direction accuracy. This is the CI generalisation gate; it exits
  non-zero when the gate fails.

Usage
-----
    uv run python -m scripts.train_bc --dataset artifacts/bc/dataset.parquet
    uv run python -m scripts.train_bc --dataset artifacts/bc/dataset.parquet --cv 3
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.training.behavioral_cloning import (
    BCRegularizationConfig,
    BehavioralCloningTrainer,
)
from backend.cognition.training.dataset.evaluation import (
    EvalReport,
    acceptance_gate,
    evaluate_policy,
    leave_tickers_out_folds,
)
from backend.cognition.training.dataset.loader import (
    Split,
    leave_tickers_out,
    load_bc_dataset,
)
from backend.cognition.training.dataset.registry import (
    RegistryRecord,
    register_model,
)
from backend.config.logging import configure_logging


def _reg(args: argparse.Namespace) -> BCRegularizationConfig:
    return BCRegularizationConfig(
        weight_decay=args.weight_decay,
        enable_dropout=args.dropout,
        input_jitter_std=args.jitter,
        entropy_coef=args.entropy,
    )


def _train_one(
    data, split: Split, args, device: str
) -> tuple[PolicyNetwork, EvalReport, float]:
    """Train on ``split`` and return (policy, held-out report, train direction acc)."""
    trainer = BehavioralCloningTrainer.from_split(
        data, split, reg=_reg(args), device=device, lr=args.lr
    )
    policy = PolicyNetwork(state_dim=data.states.shape[1])
    trainer.fit(policy, epochs=args.epochs)
    report = evaluate_policy(
        policy,
        data.states[split.val_idx],
        data.actions[split.val_idx],
        tickers=data.tickers[split.val_idx],
        device=device,
    )
    train_report = evaluate_policy(
        policy,
        data.states[split.train_idx],
        data.actions[split.train_idx],
        device=device,
    )
    return policy, report, train_report.direction_accuracy


def _auto_val_tickers(tickers: np.ndarray) -> list[str]:
    uniq = sorted(set(tickers.tolist()))
    k = max(1, math.ceil(0.2 * len(uniq)))
    return uniq[-k:]


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    p = argparse.ArgumentParser(
        description="Train/evaluate a BC policy on a versioned dataset."
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/policy_bc.pt")
    )
    p.add_argument(
        "--val-tickers",
        nargs="+",
        default=None,
        help="Held-out tickers (single mode).",
    )
    p.add_argument(
        "--cv",
        type=int,
        default=0,
        help="K-fold leave-tickers-out CV gate (K>=2).",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--dropout", action="store_true", help="Enable actor dropout."
    )
    p.add_argument(
        "--jitter", type=float, default=0.0, help="Input Gaussian-noise std."
    )
    p.add_argument(
        "--entropy", type=float, default=0.0, help="Entropy bonus coefficient."
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--min-direction-margin", type=float, default=0.05)
    p.add_argument("--max-overfit-gap", type=float, default=0.25)
    p.add_argument("--no-register", action="store_true")
    args = p.parse_args(argv)

    data = load_bc_dataset(args.dataset)
    logger.info(
        "Loaded {} samples, {} tickers, dim={}",
        len(data),
        len(set(data.tickers.tolist())),
        data.states.shape[1],
    )

    # ----- CV gate mode ----------------------------------------------------
    if args.cv >= 2:
        folds = leave_tickers_out_folds(data, k=args.cv, seed=0)
        dir_accs, base_accs, train_accs = [], [], []
        for i, split in enumerate(folds):
            _pol, rep, train_dir = _train_one(data, split, args, args.device)
            dir_accs.append(rep.direction_accuracy)
            base_accs.append(rep.baseline_direction_accuracy)
            train_accs.append(train_dir)
            logger.info(
                "Fold {}/{}: held-out direction acc={:.3f} (baseline {:.3f}, train {:.3f})",
                i + 1,
                len(folds),
                rep.direction_accuracy,
                rep.baseline_direction_accuracy,
                train_dir,
            )
        agg = EvalReport(
            accuracy=float(np.mean(dir_accs)),
            direction_accuracy=float(np.mean(dir_accs)),
            per_dimension={},
            per_ticker={},
            baseline_accuracy=float(np.mean(base_accs)),
            baseline_direction_accuracy=float(np.mean(base_accs)),
            n_val=len(data),
        )
        gate = acceptance_gate(
            agg,
            min_direction_margin=args.min_direction_margin,
            max_overfit_gap=args.max_overfit_gap,
            train_direction_accuracy=float(np.mean(train_accs)),
        )
        logger.info(
            "CV mean held-out direction acc={:.3f} vs baseline {:.3f} (train {:.3f})",
            agg.direction_accuracy,
            agg.baseline_direction_accuracy,
            float(np.mean(train_accs)),
        )
        if gate.passed:
            logger.success("BC generalisation gate PASSED.")
            return 0
        logger.error(
            "BC generalisation gate FAILED: {}", "; ".join(gate.reasons)
        )
        return 1

    # ----- single hold-out + save + register ------------------------------
    val_tickers = args.val_tickers or _auto_val_tickers(data.tickers)
    split = leave_tickers_out(data, val_tickers)
    policy, report, train_dir = _train_one(data, split, args, args.device)
    logger.info(
        "Held-out {}: direction acc={:.3f} (baseline {:.3f}, train {:.3f}); per-dim={}",
        val_tickers,
        report.direction_accuracy,
        report.baseline_direction_accuracy,
        train_dir,
        {k: round(v, 3) for k, v in report.per_dimension.items()},
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.checkpoint)
    logger.success("Saved BC policy → {}", args.checkpoint)

    if not args.no_register:
        register_model(
            RegistryRecord(
                checkpoint_path=str(args.checkpoint),
                dataset_path=str(args.dataset),
                dataset_sha256=data.manifest.dataset_sha256,
                encoder_fingerprint=data.manifest.encoder_fingerprint,
                oracle=data.manifest.oracle.name,
                seed=data.manifest.seed,
                split=f"leave_tickers_out:{','.join(val_tickers)}",
                metrics={
                    "direction_accuracy": report.direction_accuracy,
                    "baseline_direction_accuracy": report.baseline_direction_accuracy,
                    "train_direction_accuracy": train_dir,
                    "accuracy": report.accuracy,
                },
            )
        )

    gate = acceptance_gate(
        report,
        min_direction_margin=args.min_direction_margin,
        max_overfit_gap=args.max_overfit_gap,
        train_direction_accuracy=train_dir,
    )
    if not gate.passed:
        logger.warning("Acceptance gate not met: {}", "; ".join(gate.reasons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
