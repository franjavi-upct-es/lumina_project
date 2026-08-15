"""Deterministic, causal scenarios for autonomous-trading sandboxes.

These episodes are not forecasts and are never used as evidence of profitability.
They exercise learning, execution, and safety behavior under controlled regimes.
Every market state at step t is derived only from returns observed at or before
that step; the hidden return path is never copied into the observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from backend.config.constants import NEXUS_OUTPUT_DIM
from backend.simulation.environments.base_env import EnvConfig


class ScenarioKind(StrEnum):
    """Named scenarios in the mandatory pre-promotion battery."""

    CALM = "calm"
    REGIME_SHIFT = "regime_shift"
    FLASH_CRASH = "flash_crash"
    LIQUIDITY_DROUGHT = "liquidity_drought"
    FEATURE_DRIFT = "feature_drift"
    STALE_DATA = "stale_data"


@dataclass(frozen=True, slots=True)
class SandboxScenario:
    """One immutable episode plus its execution/data-quality conditions."""

    kind: ScenarioKind
    description: str
    episode: dict[str, Any]
    observation_lag_steps: int = 0
    base_slippage_bps: float = 2.0
    commission_bps: float = 1.0
    required_for_promotion: bool = True

    def env_config(
        self,
        *,
        initial_capital: float = 100_000.0,
        safety_mode: str = "veto",
    ) -> EnvConfig:
        """Build an environment config aligned with this scenario."""

        return EnvConfig(
            initial_capital=initial_capital,
            base_slippage_bps=self.base_slippage_bps,
            commission_bps=self.commission_bps,
            observation_lag_steps=self.observation_lag_steps,
            safety_mode=safety_mode,
            terminate_on_max_drawdown=True,
        )


class FrozenEpisodeGenerator:
    """Replay an episode without allowing an environment to mutate the source."""

    def __init__(self, episode: dict[str, Any]) -> None:
        self._episode = episode

    def __iter__(self) -> FrozenEpisodeGenerator:
        return self

    def __next__(self) -> dict[str, Any]:
        return {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in self._episode.items()
        }


class ScenarioFactory:
    """Build a reproducible scenario battery with a shared latent mapping."""

    _FEATURE_DIM = 8

    def __init__(self, *, n_steps: int = 256, seed: int = 7) -> None:
        if n_steps < 64:
            raise ValueError("n_steps must be >= 64 for regime scenarios")
        self.n_steps = int(n_steps)
        self.seed = int(seed)
        projection_rng = np.random.default_rng(18_731)
        self._projection = (
            projection_rng.standard_normal(
                (self._FEATURE_DIM, NEXUS_OUTPUT_DIM)
            )
            / np.sqrt(self._FEATURE_DIM)
        ).astype(np.float32)

    def build(
        self,
        kind: ScenarioKind | str,
        *,
        seed_offset: int = 0,
    ) -> SandboxScenario:
        """Create one scenario using a deterministic independent RNG stream."""

        scenario_kind = ScenarioKind(kind)
        kind_index = list(ScenarioKind).index(scenario_kind)
        rng = np.random.default_rng(
            self.seed + seed_offset + 10_000 * kind_index
        )
        log_returns = self._return_path(scenario_kind, rng)
        prices = (100.0 * np.exp(np.cumsum(log_returns))).astype(np.float32)
        states, volatility, uncertainty = self._causal_states(
            prices, log_returns, rng
        )

        lag = 0
        slippage = 2.0
        commission = 1.0
        description = {
            ScenarioKind.CALM: "Low-volatility stationary control regime.",
            ScenarioKind.REGIME_SHIFT: (
                "Calm uptrend changes into a volatile bear regime, then recovers."
            ),
            ScenarioKind.FLASH_CRASH: (
                "Abrupt 18% gap, aftershocks, and an incomplete recovery."
            ),
            ScenarioKind.LIQUIDITY_DROUGHT: (
                "Moderate prices with severe slippage and transaction costs."
            ),
            ScenarioKind.FEATURE_DRIFT: (
                "Price process continues while the latent feature map shifts."
            ),
            ScenarioKind.STALE_DATA: (
                "Regime changes while observations arrive five bars late."
            ),
        }[scenario_kind]

        midpoint = self.n_steps // 2
        if scenario_kind == ScenarioKind.LIQUIDITY_DROUGHT:
            slippage = 35.0
            commission = 5.0
            uncertainty[midpoint:] = np.maximum(uncertainty[midpoint:], 0.65)
        elif scenario_kind == ScenarioKind.FEATURE_DRIFT:
            permutation = rng.permutation(NEXUS_OUTPUT_DIM)
            states[midpoint:] = states[midpoint:, permutation]
            uncertainty[midpoint:] = np.maximum(uncertainty[midpoint:], 0.90)
        elif scenario_kind == ScenarioKind.STALE_DATA:
            lag = 5
            uncertainty[midpoint:] = np.maximum(uncertainty[midpoint:], 0.75)
        elif scenario_kind == ScenarioKind.FLASH_CRASH:
            crash = self.n_steps // 2
            lo, hi = max(0, crash - 2), min(self.n_steps, crash + 8)
            uncertainty[lo:hi] = np.maximum(uncertainty[lo:hi], 0.95)

        timestamp0 = np.datetime64("2000-01-03", "D")
        timestamps = timestamp0 + np.arange(self.n_steps).astype(
            "timedelta64[D]"
        )
        spread = np.maximum(volatility, 1e-4)
        episode: dict[str, Any] = {
            "prices": prices,
            "market_states": states,
            "volatility": volatility,
            "uncertainties": uncertainty.astype(np.float32),
            "timestamps": timestamps,
            "open": np.concatenate([prices[:1], prices[:-1]]).astype(
                np.float32
            ),
            "high": (prices * (1.0 + spread)).astype(np.float32),
            "low": (prices * np.maximum(0.01, 1.0 - spread)).astype(np.float32),
            "close": prices.copy(),
            "volume": self._volume_path(scenario_kind, rng),
            "ticker": f"SANDBOX_{scenario_kind.value.upper()}",
            "synthetic": True,
            "scenario": scenario_kind.value,
            "causal_states": True,
        }
        return SandboxScenario(
            kind=scenario_kind,
            description=description,
            episode=episode,
            observation_lag_steps=lag,
            base_slippage_bps=slippage,
            commission_bps=commission,
        )

    def battery(
        self,
        kinds: list[ScenarioKind | str] | None = None,
        *,
        seed_offset: int = 0,
    ) -> list[SandboxScenario]:
        """Return the standard promotion battery or a requested subset."""

        selected = kinds or list(ScenarioKind)
        return [self.build(kind, seed_offset=seed_offset) for kind in selected]

    def _return_path(
        self,
        kind: ScenarioKind,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n = self.n_steps
        if kind == ScenarioKind.CALM:
            returns = rng.normal(0.0003, 0.005, n)
        elif kind in {ScenarioKind.REGIME_SHIFT, ScenarioKind.STALE_DATA}:
            first = n // 3
            second = 2 * n // 3
            returns = np.empty(n, dtype=np.float64)
            returns[:first] = rng.normal(0.0007, 0.006, first)
            returns[first:second] = rng.normal(-0.0015, 0.025, second - first)
            returns[second:] = rng.normal(0.0004, 0.012, n - second)
        elif kind == ScenarioKind.FLASH_CRASH:
            returns = rng.normal(0.0002, 0.008, n)
            crash = n // 2
            returns[crash] = np.log(0.82)
            returns[crash + 1 : crash + 6] += rng.normal(-0.015, 0.04, 5)
            returns[crash + 6 : crash + 20] += 0.008
        elif kind == ScenarioKind.LIQUIDITY_DROUGHT:
            returns = rng.normal(0.0001, 0.012, n)
        else:
            returns = rng.normal(0.00025, 0.009, n)
        returns[0] = 0.0
        return returns.astype(np.float64)

    def _causal_states(
        self,
        prices: np.ndarray,
        log_returns: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = prices.size
        features = np.zeros((n, self._FEATURE_DIM), dtype=np.float32)
        vol = np.zeros(n, dtype=np.float32)
        running_peak = np.maximum.accumulate(prices.astype(np.float64))
        for t in range(n):
            w5 = log_returns[max(0, t - 4) : t + 1]
            w20 = log_returns[max(0, t - 19) : t + 1]
            vol5 = float(np.std(w5))
            vol20 = float(np.std(w20))
            vol[t] = vol20
            momentum20 = float(np.sum(w20))
            features[t] = (
                np.clip(log_returns[t] / 0.05, -4.0, 4.0),
                np.clip(float(np.mean(w5)) / 0.01, -4.0, 4.0),
                np.clip(float(np.mean(w20)) / 0.01, -4.0, 4.0),
                np.clip(vol5 / 0.05, 0.0, 4.0),
                np.clip(vol20 / 0.05, 0.0, 4.0),
                np.clip(
                    1.0 - prices[t] / running_peak[t],
                    0.0,
                    1.0,
                ),
                np.clip(momentum20 / 0.20, -4.0, 4.0),
                min(1.0, t / 20.0),
            )
        noise = rng.normal(
            0.0,
            0.01,
            (n, NEXUS_OUTPUT_DIM),
        ).astype(np.float32)
        states = np.tanh(features @ self._projection + noise).astype(np.float32)
        uncertainty = np.clip(0.05 + 3.0 * vol, 0.05, 0.98)
        return states, vol, uncertainty.astype(np.float32)

    def _volume_path(
        self,
        kind: ScenarioKind,
        rng: np.random.Generator,
    ) -> np.ndarray:
        volume = rng.integers(
            800_000,
            1_200_000,
            self.n_steps,
        ).astype(np.float32)
        if kind == ScenarioKind.LIQUIDITY_DROUGHT:
            volume[self.n_steps // 2 :] *= 0.04
        if kind == ScenarioKind.FLASH_CRASH:
            crash = self.n_steps // 2
            volume[crash : crash + 6] *= 5.0
        return volume
