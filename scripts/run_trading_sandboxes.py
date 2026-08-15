"""Run isolated evolution or no-order shadow-live trading sandboxes."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.runtime import pick_device
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.config.logging import configure_logging
from backend.data_engine.storage.redis_cache import RedisCache
from backend.simulation.sandbox.evolution import (
    EvolutionConfig,
    EvolutionSandbox,
)
from backend.simulation.sandbox.scenarios import ScenarioFactory, ScenarioKind
from backend.simulation.sandbox.shadow import (
    ShadowLiveConfig,
    ShadowLiveRecorder,
)

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Isolated champion-challenger testing. No command promotes a model "
            "or sends a broker order."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    evolve = sub.add_parser(
        "evolve",
        help="Process a causal scenario and evaluate an isolated challenger.",
    )
    _checkpoint_args(evolve)
    evolve.add_argument(
        "--training-scenario",
        choices=[item.value for item in ScenarioKind],
        default=ScenarioKind.REGIME_SHIFT.value,
    )
    evolve.add_argument("--steps", type=int, default=256)
    evolve.add_argument("--seed", type=int, default=7)
    evolve.add_argument("--update-interval", type=int, default=32)
    evolve.add_argument("--label-horizon", type=int, default=5)
    evolve.add_argument("--update-epochs", type=int, default=2)
    evolve.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to artifacts/sandboxes/evolution_<UTC timestamp>.",
    )
    evolve.add_argument(
        "--require-promotion",
        action="store_true",
        help="Return exit code 1 when the advisory promotion gate fails.",
    )

    shadow = sub.add_parser(
        "shadow-live",
        help="Compare policies on fresh Redis states without a broker.",
    )
    _checkpoint_args(shadow)
    shadow.add_argument(
        "--challenger",
        type=Path,
        help="Optional challenger checkpoint produced by evolve.",
    )
    shadow.add_argument("--tickers", nargs="+", required=True)
    shadow.add_argument("--records", type=int, default=100)
    shadow.add_argument("--poll-seconds", type=float, default=1.0)
    shadow.add_argument("--max-tick-age-seconds", type=float, default=120.0)
    shadow.add_argument("--max-idle-seconds", type=float, default=300.0)
    shadow.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to artifacts/sandboxes/shadow_<UTC timestamp>.jsonl.",
    )
    return parser


def _checkpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/agent/final.pt"),
        help="Frozen champion checkpoint.",
    )
    parser.add_argument(
        "--allow-random",
        action="store_true",
        help="Explicit smoke-test opt-in when the checkpoint is absent.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
    )


def _load_policy(
    checkpoint: Path,
    *,
    device: str,
    allow_random: bool,
) -> PolicyNetwork:
    policy = PolicyNetwork(state_dim=_STATE_DIM, action_dim=ACTION_DIM)
    if not checkpoint.is_file():
        if not allow_random:
            raise FileNotFoundError(
                f"checkpoint missing at {checkpoint}; pass --allow-random only "
                "for a smoke test"
            )
        policy._sandbox_random_initialization = True  # type: ignore[assignment]
        return policy.to(device).eval()
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    state_dict = (
        payload.get("model", payload) if isinstance(payload, dict) else payload
    )
    policy.load_state_dict(state_dict)
    return policy.to(device).eval()


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _run_evolution(args: argparse.Namespace) -> int:
    device = args.device or pick_device()
    champion = _load_policy(
        args.checkpoint,
        device=device,
        allow_random=args.allow_random,
    )
    factory = ScenarioFactory(n_steps=args.steps, seed=args.seed)
    training = factory.build(args.training_scenario)
    evaluation = factory.battery(seed_offset=50_000)
    config = EvolutionConfig(
        update_interval=args.update_interval,
        label_horizon=args.label_horizon,
        update_epochs=args.update_epochs,
    )
    sandbox = EvolutionSandbox(
        champion,
        config=config,
        device=device,
        seed=args.seed,
    )
    result = sandbox.run(training, evaluation)
    if bool(getattr(champion, "_sandbox_random_initialization", False)):
        result.promotion.eligible = False
        result.promotion.reasons.insert(
            0,
            "randomly initialized champions are smoke tests and cannot be "
            "promoted",
        )
    output_dir = args.output_dir or (
        Path("artifacts/sandboxes") / f"evolution_{_stamp()}"
    )
    sandbox.save(result, output_dir)

    print(f"champion    : {result.champion_fingerprint[:16]}")
    print(f"challenger  : {result.challenger_fingerprint[:16]}")
    print(f"generations : {len(result.trace)}")
    print(f"param drift : {result.relative_parameter_drift:.6f}")
    print(f"action drift: {result.mean_action_drift:.6f}")
    print(f"eligible    : {result.promotion.eligible}")
    for reason in result.promotion.reasons:
        print(f"  - {reason}")
    print(f"artifacts   : {output_dir}")
    if args.require_promotion and not result.promotion.eligible:
        return 1
    return 0


async def _run_shadow_async(args: argparse.Namespace) -> int:
    device = args.device or pick_device()
    champion = _load_policy(
        args.checkpoint,
        device=device,
        allow_random=args.allow_random,
    )
    challenger = (
        _load_policy(args.challenger, device=device, allow_random=False)
        if args.challenger
        else None
    )
    output = args.output or (
        Path("artifacts/sandboxes") / f"shadow_{_stamp()}.jsonl"
    )
    redis = RedisCache()
    await redis.connect()
    try:
        recorder = ShadowLiveRecorder(
            redis=redis,
            champion=champion,
            challenger=challenger,
            config=ShadowLiveConfig(
                tickers=args.tickers,
                max_records=args.records,
                poll_interval_seconds=args.poll_seconds,
                max_tick_age_seconds=args.max_tick_age_seconds,
                max_idle_seconds=args.max_idle_seconds,
            ),
            output_path=output,
            device=device,
        )
        summary = await recorder.run()
    finally:
        await redis.disconnect()
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parser().parse_args(argv)
    try:
        if args.command == "evolve":
            return _run_evolution(args)
        return asyncio.run(_run_shadow_async(args))
    except (FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"sandbox failed closed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
