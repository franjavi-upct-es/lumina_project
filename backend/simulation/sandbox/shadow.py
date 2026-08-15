"""No-order shadow-live comparison against fresh assembled market states."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent
from backend.cognition.agent.uncertainty_gate import (
    UncertaintyGate,
    UncertaintyGateConfig,
)
from backend.config.constants import NEXUS_OUTPUT_DIM
from backend.data_engine.storage.redis_cache import RedisCache, k_tick_latest
from backend.integration.agent_loop import k_market_state


@dataclass(slots=True)
class ShadowLiveConfig:
    """Freshness and collection limits for a no-order live observation."""

    tickers: list[str]
    max_records: int = 100
    poll_interval_seconds: float = 1.0
    max_tick_age_seconds: float = 120.0
    max_idle_seconds: float = 300.0
    mc_samples: int = 5

    def __post_init__(self) -> None:
        if not self.tickers:
            raise ValueError("at least one ticker is required")
        if self.max_records <= 0:
            raise ValueError("max_records must be positive")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")


class ShadowLiveRecorder:
    """Observe live states and outcomes without importing or calling a broker."""

    def __init__(
        self,
        *,
        redis: RedisCache,
        champion: PolicyNetwork,
        challenger: PolicyNetwork | None,
        config: ShadowLiveConfig,
        output_path: Path,
        device: str = "cpu",
    ) -> None:
        self.redis = redis
        self.config = config
        self.output_path = output_path
        self.device = device
        self._champion = self._agent(champion)
        self._challenger = (
            self._agent(challenger) if challenger is not None else None
        )
        self._pending: dict[str, dict[str, Any]] = {}
        self._last_tick_id: dict[str, int] = {}

    async def run(self) -> dict[str, Any]:
        """Collect delayed one-tick outcomes and return a compact summary."""

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text("")
        completed = 0
        skipped = 0
        last_progress = time.monotonic()
        while completed < self.config.max_records:
            for ticker in self.config.tickers:
                item = await self._read(ticker)
                if item is None:
                    skipped += 1
                    continue
                tick_id = item["tick_timestamp_ms"]
                if self._last_tick_id.get(ticker) == tick_id:
                    continue
                self._last_tick_id[ticker] = tick_id
                current = self._decision_record(ticker, item)
                previous = self._pending.get(ticker)
                if previous is not None:
                    previous["next_price"] = current["price"]
                    previous["realized_return"] = (
                        current["price"] / previous["price"] - 1.0
                    )
                    previous["outcome_matured"] = True
                    self._append(previous)
                    completed += 1
                    last_progress = time.monotonic()
                    if completed >= self.config.max_records:
                        break
                self._pending[ticker] = current
            if time.monotonic() - last_progress > self.config.max_idle_seconds:
                raise TimeoutError(
                    "shadow-live collection made no progress before the idle "
                    "deadline; verify that market-state services are running"
                )
            if completed < self.config.max_records:
                await asyncio.sleep(self.config.poll_interval_seconds)

        for pending in self._pending.values():
            if not pending.get("outcome_matured"):
                self._append(pending)
        return {
            "records_with_matured_outcomes": completed,
            "skipped_reads": skipped,
            "output_path": str(self.output_path),
            "orders_submitted": 0,
        }

    async def _read(self, ticker: str) -> dict[str, Any] | None:
        raw_state, raw_tick = await asyncio.gather(
            self.redis.client.get(k_market_state(ticker)),
            self.redis.client.get(k_tick_latest(ticker)),
        )
        if raw_state is None or raw_tick is None:
            return None
        state = np.frombuffer(cast(bytes, raw_state), dtype=np.float32).copy()
        if state.shape != (NEXUS_OUTPUT_DIM,) or not np.isfinite(state).all():
            return None
        tick = json.loads(raw_tick)
        price = float(tick.get("c", 0.0))
        timestamp_ms = int(tick.get("t", 0))
        if price <= 0 or timestamp_ms <= 0:
            return None
        timestamp = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC)
        age_seconds = (datetime.now(UTC) - timestamp).total_seconds()
        if age_seconds < -5.0 or age_seconds > self.config.max_tick_age_seconds:
            return None
        return {
            "state": state,
            "price": price,
            "tick_timestamp_ms": timestamp_ms,
            "tick_timestamp": timestamp.isoformat(),
            "tick_age_seconds": age_seconds,
        }

    def _decision_record(
        self,
        ticker: str,
        item: dict[str, Any],
    ) -> dict[str, Any]:
        portfolio = np.asarray([0.0, 1.0, 0.0, 0.5], dtype=np.float32)
        observation = np.concatenate([item["state"], portfolio])
        champion = self._act(self._champion, observation)
        challenger = (
            self._act(self._challenger, observation)
            if self._challenger is not None
            else None
        )
        drift = (
            float(
                np.linalg.norm(
                    np.asarray(challenger["action"])
                    - np.asarray(champion["action"])
                )
            )
            if challenger is not None
            else 0.0
        )
        return {
            "ticker": ticker,
            "observed_at": datetime.now(UTC).isoformat(),
            "tick_timestamp_ms": item["tick_timestamp_ms"],
            "tick_timestamp": item["tick_timestamp"],
            "tick_age_seconds": item["tick_age_seconds"],
            "price": item["price"],
            "champion": champion,
            "challenger": challenger,
            "action_l2_drift": drift,
            "outcome_matured": False,
            "realized_return": None,
            "next_price": None,
            "orders_submitted": 0,
        }

    @staticmethod
    def _act(agent: PPOAgent, observation: np.ndarray) -> dict[str, Any]:
        action, _lp, value, uncertainty, vetoed = agent.act(
            observation, deterministic=True
        )
        return {
            "action": action.tolist(),
            "value": float(value),
            "epistemic_uncertainty": float(uncertainty),
            "vetoed": bool(vetoed),
        }

    def _agent(self, policy: PolicyNetwork | None) -> PPOAgent:
        if policy is None:
            raise ValueError("policy is required")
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

    def _append(self, payload: dict[str, Any]) -> None:
        with self.output_path.open("a") as handle:
            handle.write(json.dumps(payload, allow_nan=False) + "\n")
