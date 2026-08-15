"""Report generation and evidence summaries for article simulations."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from backend.simulation.arena.runner import ArenaRunner
from backend.simulation.arena.schemas import CounterfactualPair

if TYPE_CHECKING:
    from .models import ScenarioSpec


def _status_evidence(
    nexus_metrics: Sequence[dict[str, float | str]],
    arena_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    initial_val = _metric_value(nexus_metrics, "initial", "val", "loss")
    hard_val = _metric_value(nexus_metrics, "hard_example", "val", "loss")
    test_dir = _metric_value(
        nexus_metrics, "hard_example", "test", "directional_accuracy"
    )
    test_naive = _metric_value(
        nexus_metrics,
        "hard_example",
        "test",
        "naive_directional_accuracy",
    )
    improved_scenarios = 0
    compared_scenarios = 0
    by_key = {(r["phase"], r["scenario"]): r for r in arena_rows}
    for (_phase, scenario), post in by_key.items():
        if post["phase"] != "post_feedback":
            continue
        baseline = by_key.get(("baseline_eval", scenario))
        if baseline is None or post["split"] not in {"val", "test"}:
            continue
        compared_scenarios += 1
        if float(post["mean_sharpe"]) > float(baseline["mean_sharpe"]):
            improved_scenarios += 1
    nexus_val_improved = _finite_lt(hard_val, initial_val)
    test_beats_naive = _finite_gt(test_dir, test_naive)
    arena_majority_improved = bool(
        compared_scenarios
        and improved_scenarios >= math.ceil(compared_scenarios / 2)
    )
    flags = [nexus_val_improved, test_beats_naive, arena_majority_improved]
    return {
        "nexus_val_improved": nexus_val_improved,
        "test_beats_naive": test_beats_naive,
        "arena_majority_improved": arena_majority_improved,
        "arena_improved_scenarios": improved_scenarios,
        "arena_compared_scenarios": compared_scenarios,
        "evidence_count": sum(1 for flag in flags if flag),
        "evidence_total": len(flags),
    }


def _finite_lt(left: float, right: float) -> bool:
    return math.isfinite(left) and math.isfinite(right) and left < right


def _finite_gt(left: float, right: float) -> bool:
    return math.isfinite(left) and math.isfinite(right) and left > right


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default), encoding="utf-8"
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_metric_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    flat: list[dict[str, Any]] = []
    for row in rows:
        base = {"phase": row.get("phase"), "split": row.get("split")}
        for key, value in row.items():
            if key in {"phase", "split"}:
                continue
            flat.append({**base, "metric": key, "value": value})
    _write_csv(path, flat)


def _rows_to_nested_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    nested: dict[str, Any] = {}
    for row in rows:
        phase = str(row.get("phase"))
        split = str(row.get("split"))
        target = nested.setdefault(phase, {}).setdefault(split, {})
        target.update(
            {
                key: value
                for key, value in row.items()
                if key not in {"phase", "split"}
            }
        )
    return nested


def _feedback_diagnosis(arena_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quantify the counterfactual feedback loop on the val+test scenarios.

    Mirrors the ``tab:repeat-rate`` analysis in the technical paper: the
    bad-action-repeat-rate collapse is *necessary* but not *sufficient* for a
    usable update. We pair the repeat-rate change with the mean Sharpe change
    and emit a categorical verdict so the artifact states, on its own, whether
    feedback (a) corrected the isolated mistake and (b) helped risk-adjusted
    return.
    """
    by_key = {(r["phase"], r["scenario"]): r for r in arena_rows}
    repeat_base: list[float] = []
    repeat_post: list[float] = []
    dsharpe: list[float] = []
    for (phase, scenario), post in by_key.items():
        if phase != "post_feedback" or post.get("split") not in {"val", "test"}:
            continue
        baseline = by_key.get(("baseline_eval", scenario))
        if baseline is None:
            continue
        repeat_base.append(float(baseline["bad_action_repeat_rate"]))
        repeat_post.append(float(post["bad_action_repeat_rate"]))
        dsharpe.append(
            float(post["mean_sharpe"]) - float(baseline["mean_sharpe"])
        )

    if not dsharpe:
        return {"scenarios": 0, "verdict": "no arena comparison"}

    mean_base = sum(repeat_base) / len(repeat_base)
    mean_post = sum(repeat_post) / len(repeat_post)
    delta_repeat = mean_post - mean_base
    avg_dsharpe = sum(dsharpe) / len(dsharpe)

    # "Collapse" = the policy mostly stopped repeating the bad action.
    collapsed = mean_post <= 0.5 and delta_repeat <= -0.25
    if collapsed and avg_dsharpe >= 0.0:
        verdict = "collapse + edge (learned signal)"
    elif collapsed and avg_dsharpe < -0.5:
        verdict = "over-correction (Sharpe destroyed)"
    elif collapsed:
        verdict = "collapse, no edge"
    elif avg_dsharpe > 0.02:
        verdict = "return-only gain (not attributable to feedback)"
    elif delta_repeat > 0.01:
        verdict = "mistakes persist"
    else:
        verdict = "no update"

    return {
        "scenarios": len(dsharpe),
        "repeat_rate_baseline": mean_base,
        "repeat_rate_post_feedback": mean_post,
        "repeat_rate_delta": delta_repeat,
        "avg_valtest_dsharpe": avg_dsharpe,
        "repeat_collapsed": collapsed,
        "verdict": verdict,
    }


def _write_article_summary(
    path: Path,
    *,
    status: str,
    inventory: dict[str, Any],
    split_manifest: dict[str, Any],
    nexus_metrics: Sequence[dict[str, Any]],
    arena_rows: Sequence[dict[str, Any]],
    feedback_pairs: Sequence[CounterfactualPair],
) -> None:
    initial_val = _metric_value(nexus_metrics, "initial", "val", "loss")
    hard_val = _metric_value(nexus_metrics, "hard_example", "val", "loss")
    test_dir = _metric_value(
        nexus_metrics, "hard_example", "test", "directional_accuracy"
    )
    test_naive = _metric_value(
        nexus_metrics, "hard_example", "test", "naive_directional_accuracy"
    )
    evidence = _status_evidence(nexus_metrics, arena_rows)
    lines = [
        "# Lumina Article Simulation Summary",
        "",
        f"Run status: **{status}**",
        (
            "Evidence gates: "
            f"{evidence['evidence_count']}/{evidence['evidence_total']} "
            f"(nexus-val={'pass' if evidence['nexus_val_improved'] else 'fail'}, "
            f"test-naive={'pass' if evidence['test_beats_naive'] else 'fail'}, "
            f"arena-sharpe={evidence['arena_improved_scenarios']}/"
            f"{evidence['arena_compared_scenarios']})."
        ),
        "",
        "## Data Reality",
        "",
        f"- Used tickers: {inventory.get('n_used_tickers', 0)}",
        f"- Date range: {inventory.get('start')} to {inventory.get('end')}",
        f"- Detected cadence: {inventory.get('detected_cadence')}",
        "- News modality: zero-filled because `news_events` is empty.",
        "- Graph modality: correlation-derived because supply-chain rows are absent.",
        "",
        "## Nexus Learning",
        "",
        f"- Validation MSE moved from {initial_val:.6f} to {hard_val:.6f}.",
        f"- Test directional accuracy is {test_dir:.3f} versus naive {test_naive:.3f}.",
        "",
        "## Arena Feedback",
        "",
        f"- Counterfactual pairs generated from train/val scenarios: {len(feedback_pairs)}",
    ]
    for row in arena_rows:
        if row["phase"] in {"baseline_eval", "post_feedback"}:
            lines.append(
                f"- {row['phase']} / {row['scenario']}: "
                f"Sharpe={float(row['mean_sharpe']):.3f}, "
                f"bad-action-repeat={float(row['bad_action_repeat_rate']):.3f}, "
                f"bad-action-distance-p50="
                f"{float(row.get('bad_action_distance_p50', 0.0)):.3f}"
            )
    diagnosis = _feedback_diagnosis(arena_rows)
    if diagnosis.get("scenarios"):
        lines.extend(
            [
                "",
                "## Feedback Diagnosis",
                "",
                (
                    "- Bad-action-repeat rate (val+test mean): "
                    f"{diagnosis['repeat_rate_baseline']:.3f} (baseline) "
                    f"→ {diagnosis['repeat_rate_post_feedback']:.3f} (post-feedback), "
                    f"Δ={diagnosis['repeat_rate_delta']:+.3f}."
                ),
                f"- Mean val+test Sharpe change ΔS_VT: {diagnosis['avg_valtest_dsharpe']:+.3f}.",
                (
                    "- Repeat-rate collapse (necessary condition): "
                    f"{'yes' if diagnosis['repeat_collapsed'] else 'no'}."
                ),
                f"- Verdict: **{diagnosis['verdict']}**.",
            ]
        )
    lines.extend(
        [
            "",
            "## Split Contract",
            "",
            f"- Train windows end by {split_manifest['train_end']}.",
            f"- Validation windows are inside {split_manifest['val_start']} to "
            f"{split_manifest['val_end']}.",
            f"- Test windows start at {split_manifest['test_start']} or later.",
            "",
            "These results are article-demo evidence, not a production trading claim.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_top_counterfactuals(
    path: Path, pairs: Sequence[CounterfactualPair]
) -> None:
    lines = ["# Top Counterfactual Examples", ""]
    for pair in sorted(pairs, key=lambda p: -p.confidence_score)[:10]:
        lines.append(
            f"- Step {pair.divergence_step_index}: good={pair.good_action_vector}, "
            f"bad={pair.bad_action_vector}, confidence={pair.confidence_score:.3f}, "
            f"Sharpe delta={pair.good_outcome_sharpe - pair.bad_outcome_sharpe:.3f}"
        )
    if len(lines) == 2:
        lines.append("- No counterfactual pairs were produced.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_scenario_run_figures(
    run_dir: Path,
    phase: str,
    scenario: ScenarioSpec,
    runner: ArenaRunner,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning(
            "Skipping scenario figures because matplotlib is unavailable: {}",
            exc,
        )
        return

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_file_stem(f"{phase}_{scenario.name}")

    plt.figure(figsize=(8, 4))
    for tid, returns in enumerate(runner._returns_history):
        arr = np.asarray(returns, dtype=np.float64)
        if arr.size == 0:
            continue
        equity = np.cumprod(1.0 + arr)
        plt.plot(equity, linewidth=1.2, alpha=0.8, label=f"traj {tid}")
    plt.title(f"Scenario Equity: {phase} / {scenario.name}")
    plt.xlabel("Step")
    plt.ylabel("Equity multiple")
    if runner._returns_history:
        plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / f"equity_{stem}.png")
    plt.close()

    steps: list[int] = []
    mean_distances: list[float] = []
    for step, records_by_traj in sorted(runner._records_by_step.items()):
        actions = [
            np.asarray(record.action_vector, dtype=np.float32)
            for record in records_by_traj.values()
        ]
        distances = [
            float(np.linalg.norm(actions[i] - actions[j]))
            for i in range(len(actions))
            for j in range(i + 1, len(actions))
        ]
        steps.append(step)
        mean_distances.append(float(np.mean(distances)) if distances else 0.0)

    plt.figure(figsize=(8, 4))
    plt.plot(steps, mean_distances, color="#3B82F6", linewidth=1.5)
    plt.title(f"Action Divergence: {phase} / {scenario.name}")
    plt.xlabel("Step")
    plt.ylabel("Mean pairwise L2")
    plt.tight_layout()
    plt.savefig(fig_dir / f"action_divergence_{stem}.png")
    plt.close()


def _safe_file_stem(value: str) -> str:
    return "".join(
        ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value
    )


def _write_figures(
    run_dir: Path,
    history: Sequence[dict[str, Any]],
    nexus_metrics: Sequence[dict[str, Any]],
    arena_rows: Sequence[dict[str, Any]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning(
            "Skipping figures because matplotlib is unavailable: {}", exc
        )
        return
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if history:
        plt.figure(figsize=(8, 4))
        plt.plot([r["train_loss"] for r in history])
        plt.title("Nexus Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(fig_dir / "learning_curves.png")
        plt.close()

    hard_rows = [r for r in nexus_metrics if r.get("phase") == "hard_example"]
    if hard_rows:
        labels = [
            str(r["split"]) for r in hard_rows if "directional_accuracy" in r
        ]
        values = [
            float(r["directional_accuracy"])
            for r in hard_rows
            if "directional_accuracy" in r
        ]
        naive = [
            float(r["naive_directional_accuracy"])
            for r in hard_rows
            if "naive_directional_accuracy" in r
        ]
        x = np.arange(len(labels))
        plt.figure(figsize=(8, 4))
        plt.bar(x - 0.2, values, width=0.4, label="Nexus")
        plt.bar(x + 0.2, naive, width=0.4, label="Naive")
        plt.xticks(x, labels)
        plt.ylim(0, 1)
        plt.legend()
        plt.title("Directional Accuracy")
        plt.tight_layout()
        plt.savefig(fig_dir / "directional_accuracy.png")
        plt.close()

    eval_rows = [
        r
        for r in arena_rows
        if r.get("phase") in {"baseline_eval", "post_feedback"}
    ]
    if eval_rows:
        scenarios = sorted({r["scenario"] for r in eval_rows})
        baseline = [
            float(
                next(
                    (
                        r["mean_sharpe"]
                        for r in eval_rows
                        if r["scenario"] == s and r["phase"] == "baseline_eval"
                    ),
                    0.0,
                )
            )
            for s in scenarios
        ]
        post = [
            float(
                next(
                    (
                        r["mean_sharpe"]
                        for r in eval_rows
                        if r["scenario"] == s and r["phase"] == "post_feedback"
                    ),
                    0.0,
                )
            )
            for s in scenarios
        ]
        x = np.arange(len(scenarios))
        plt.figure(figsize=(10, 4))
        plt.bar(x - 0.2, baseline, width=0.4, label="Baseline")
        plt.bar(x + 0.2, post, width=0.4, label="Post feedback")
        plt.xticks(x, scenarios, rotation=20, ha="right")
        plt.ylabel("Mean Sharpe")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "arena_sharpe.png")
        plt.close()


def _metric_value(
    rows: Sequence[dict[str, Any]],
    phase: str,
    split: str,
    metric: str,
) -> float:
    for row in rows:
        if (
            row.get("phase") == phase
            and row.get("split") == split
            and metric in row
        ):
            return float(row[metric])
    return math.nan


def _json_default(value: object) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )
