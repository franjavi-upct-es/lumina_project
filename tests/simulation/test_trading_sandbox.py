"""Behavioral safety tests for causal evolution and no-order shadow live."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.data_engine.storage.redis_cache import k_tick_latest
from backend.integration.agent_loop import k_market_state
from backend.simulation.sandbox.evolution import (
    EvolutionConfig,
    EvolutionSandbox,
)
from backend.simulation.sandbox.scenarios import (
    ScenarioFactory,
    ScenarioKind,
)
from backend.simulation.sandbox.shadow import (
    ShadowLiveConfig,
    ShadowLiveRecorder,
)

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


def _small_policy() -> PolicyNetwork:
    torch.manual_seed(3)
    return PolicyNetwork(
        state_dim=_STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=32,
        actor_dropout=0.1,
        critic_dropout=0.1,
    )


def test_scenario_factory_is_reproducible_and_causal() -> None:
    factory = ScenarioFactory(n_steps=64, seed=17)
    first = factory.build(ScenarioKind.FLASH_CRASH)
    second = factory.build(ScenarioKind.FLASH_CRASH)
    np.testing.assert_array_equal(
        first.episode["prices"], second.episode["prices"]
    )
    np.testing.assert_array_equal(
        first.episode["market_states"], second.episode["market_states"]
    )
    assert first.episode["causal_states"] is True
    assert first.episode["market_states"].shape == (64, NEXUS_OUTPUT_DIM)

    # Replacing only the future return path must not alter prior states.
    cut = 31
    returns_a = np.linspace(-0.01, 0.01, 64)
    returns_a[0] = 0.0
    returns_b = returns_a.copy()
    returns_b[cut:] = -0.04
    prices_a = 100.0 * np.exp(np.cumsum(returns_a))
    prices_b = 100.0 * np.exp(np.cumsum(returns_b))
    states_a, _vol_a, _unc_a = factory._causal_states(
        prices_a,
        returns_a,
        np.random.default_rng(99),
    )
    states_b, _vol_b, _unc_b = factory._causal_states(
        prices_b,
        returns_b,
        np.random.default_rng(99),
    )
    np.testing.assert_array_equal(states_a[:cut], states_b[:cut])


def test_scenario_battery_models_execution_and_data_failures() -> None:
    factory = ScenarioFactory(n_steps=64, seed=21)
    liquidity = factory.build(ScenarioKind.LIQUIDITY_DROUGHT)
    stale = factory.build(ScenarioKind.STALE_DATA)
    drift = factory.build(ScenarioKind.FEATURE_DRIFT)
    assert liquidity.base_slippage_bps == 35.0
    assert liquidity.commission_bps == 5.0
    assert stale.observation_lag_steps == 5
    assert float(np.min(drift.episode["uncertainties"][32:])) == pytest.approx(
        0.90
    )


def test_evolution_keeps_champion_immutable_and_writes_audit(
    tmp_path: Path,
) -> None:
    champion = _small_policy()
    champion_before = {
        name: value.detach().clone()
        for name, value in champion.state_dict().items()
    }
    config = EvolutionConfig(
        update_interval=16,
        label_horizon=2,
        replay_capacity=64,
        min_replay_samples=8,
        update_epochs=1,
        batch_size=8,
        learning_rate=2e-5,
        mc_samples=2,
    )
    sandbox = EvolutionSandbox(champion, config=config, device="cpu", seed=5)
    factory = ScenarioFactory(n_steps=64, seed=5)
    training = factory.build(ScenarioKind.REGIME_SHIFT)
    evaluation = [
        factory.build(ScenarioKind.CALM, seed_offset=10_000),
        factory.build(ScenarioKind.FLASH_CRASH, seed_offset=10_000),
    ]

    result = sandbox.run(training, evaluation)

    assert result.trace
    assert all(np.isfinite(item["update_loss"]) for item in result.trace)
    assert result.relative_parameter_drift > 0.0
    assert result.champion_fingerprint != result.challenger_fingerprint
    for name, value in champion.state_dict().items():
        torch.testing.assert_close(value, champion_before[name])

    output = tmp_path / "evolution"
    sandbox.save(result, output)
    assert {path.name for path in output.iterdir()} == {
        "challenger.pt",
        "evolution.jsonl",
        "promotion_decision.json",
        "report.json",
    }
    report = json.loads((output / "report.json").read_text())
    assert report["champion_fingerprint"] == result.champion_fingerprint
    assert isinstance(report["promotion"]["eligible"], bool)


def test_promotion_fails_closed_without_evaluation_scenarios() -> None:
    sandbox = EvolutionSandbox(_small_policy(), device="cpu")
    decision = sandbox._promotion_decision([], [], 0.0, 0.0)
    assert decision.eligible is False
    assert decision.reasons == ["no evaluation scenarios were supplied"]


class _FakeRedisClient:
    def __init__(self, values: dict[str, bytes]) -> None:
        self.values = values

    async def get(self, key: str) -> bytes | None:
        return self.values.get(key)


class _FakeRedis:
    def __init__(self, values: dict[str, bytes]) -> None:
        self.client = _FakeRedisClient(values)


@pytest.mark.asyncio
async def test_shadow_live_accepts_fresh_state_and_never_submits_orders(
    tmp_path: Path,
) -> None:
    ticker = "SPY"
    timestamp_ms = int(datetime.now(UTC).timestamp() * 1000)
    state = np.linspace(-0.5, 0.5, NEXUS_OUTPUT_DIM, dtype=np.float32)
    tick = json.dumps({"c": 512.25, "t": timestamp_ms}).encode()
    redis = _FakeRedis(
        {
            k_market_state(ticker): state.tobytes(),
            k_tick_latest(ticker): tick,
        }
    )
    recorder = ShadowLiveRecorder(
        redis=cast(Any, redis),
        champion=_small_policy(),
        challenger=_small_policy(),
        config=ShadowLiveConfig(
            tickers=[ticker],
            max_records=1,
            poll_interval_seconds=0.001,
            mc_samples=2,
        ),
        output_path=tmp_path / "shadow.jsonl",
        device="cpu",
    )

    item = await recorder._read(ticker)
    assert item is not None
    record = recorder._decision_record(ticker, item)
    assert record["orders_submitted"] == 0
    assert record["outcome_matured"] is False
    assert len(record["champion"]["action"]) == ACTION_DIM
    assert np.isfinite(record["champion"]["epistemic_uncertainty"])


@pytest.mark.asyncio
async def test_shadow_live_rejects_stale_ticks(tmp_path: Path) -> None:
    ticker = "SPY"
    stale_ms = int((datetime.now(UTC).timestamp() - 600.0) * 1000)
    state = np.zeros(NEXUS_OUTPUT_DIM, dtype=np.float32)
    redis = _FakeRedis(
        {
            k_market_state(ticker): state.tobytes(),
            k_tick_latest(ticker): json.dumps(
                {"c": 100.0, "t": stale_ms}
            ).encode(),
        }
    )
    recorder = ShadowLiveRecorder(
        redis=cast(Any, redis),
        champion=_small_policy(),
        challenger=None,
        config=ShadowLiveConfig(tickers=[ticker], max_tick_age_seconds=30.0),
        output_path=tmp_path / "stale.jsonl",
        device="cpu",
    )
    assert await recorder._read(ticker) is None
