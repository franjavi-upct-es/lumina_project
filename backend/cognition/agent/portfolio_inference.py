# backend/cognition/agent/portfolio_inference.py
"""Serving-time portfolio allocation — turn market states into target weights.

The inference counterpart to :class:`~backend.simulation.environments.portfolio_env.PortfolioTradingEnv`.
Given the current per-asset 256-d ``market_state`` for a universe (plus the live
portfolio context), it produces the deterministic target weights the trained
allocator wants to hold — reusing the *exact* policy network and the *exact*
weight-decode (:func:`decode_portfolio_weights`) the env trains on, so there is no
train/serve skew.

This is deliberately framework-light (no env, no Gym loop): just
``market_states → weights``, callable from a CLI, a live Redis loop, or an API.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.runtime import pick_device
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.simulation.environments.portfolio_env import (
    decode_portfolio_weights,
)

_STATE_DIM = NEXUS_OUTPUT_DIM + 4


class PortfolioAllocator:
    """Deterministic portfolio allocator over a fixed universe.

    Parameters
    ----------
    checkpoint : Path | str
        Trained policy state-dict (``models/agent/portfolio.pt``).
    tickers : list[str]
        Universe, in the same row order the model expects.
    allocation, softmax_temperature, long_only :
        Weight-decode settings; must match the training config (read these from
        the checkpoint manifest when available — see :meth:`from_checkpoint`).
    allow_random : bool
        Explicit smoke-test opt-in for an absent checkpoint. Serving fails
        closed by default so an untrained allocator cannot place trades by
        accident.
    """

    def __init__(
        self,
        checkpoint: Path | str,
        tickers: list[str],
        *,
        device: str | None = None,
        allocation: str = "softmax",
        softmax_temperature: float = 0.5,
        long_only: bool = True,
        allow_random: bool = False,
    ) -> None:
        self.tickers = list(tickers)
        self.device = device or pick_device()
        self.allocation = allocation
        self.softmax_temperature = softmax_temperature
        self.long_only = long_only

        self.policy = PolicyNetwork(
            state_dim=_STATE_DIM, action_dim=ACTION_DIM
        ).to(self.device)
        path = Path(checkpoint)
        if path.is_file():
            state = torch.load(
                path, map_location=self.device, weights_only=True
            )
            state_dict = (
                state.get("model", state) if isinstance(state, dict) else state
            )
            self.policy.load_state_dict(state_dict)
            logger.info("PortfolioAllocator loaded policy from {}", path)
        else:
            if not allow_random:
                raise FileNotFoundError(
                    f"Portfolio checkpoint missing at {path}. Train the "
                    "allocator first or pass allow_random=True only for an "
                    "explicit smoke test."
                )
            logger.warning(
                "Checkpoint {} missing; explicit smoke-test mode uses random "
                "weights.",
                path,
            )
        self.policy.eval()

    # ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path | str,
        *,
        device: str | None = None,
        allow_random: bool = False,
    ) -> PortfolioAllocator:
        """Build an allocator reading universe + decode settings from the
        checkpoint's ``.manifest.json`` (faithful serving, no skew)."""
        path = Path(checkpoint)
        manifest_path = path.with_suffix(".manifest.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"No manifest at {manifest_path}; pass tickers explicitly via "
                "the constructor instead."
            )
        m = json.loads(manifest_path.read_text())
        tickers = m.get("tickers")
        if not tickers:
            raise ValueError(f"Manifest {manifest_path} has no 'tickers'.")
        return cls(
            checkpoint=path,
            tickers=tickers,
            device=device,
            allocation=m.get("allocation", "softmax"),
            softmax_temperature=m.get("softmax_temperature", 0.5),
            long_only=m.get("long_only", True),
            allow_random=allow_random,
        )

    # ------------------------------------------------------------------
    def _build_state(
        self,
        market_states: np.ndarray,
        current_weights: np.ndarray | None,
        equity_ratio: float,
        drawdown: float,
        progress: float,
    ) -> np.ndarray:
        n = market_states.shape[0]
        weights = (
            np.zeros(n, dtype=np.float32)
            if current_weights is None
            else np.asarray(current_weights, dtype=np.float32)
        )
        portfolio = np.stack(
            [
                weights,
                np.full(n, equity_ratio, dtype=np.float32),
                np.full(n, drawdown, dtype=np.float32),
                np.full(n, progress, dtype=np.float32),
            ],
            axis=1,
        )
        return np.concatenate(
            [market_states.astype(np.float32), portfolio], axis=1
        )

    # ------------------------------------------------------------------
    def allocate(
        self,
        market_states: np.ndarray,
        *,
        current_weights: np.ndarray | None = None,
        equity_ratio: float = 1.0,
        drawdown: float = 0.0,
        progress: float = 1.0,
    ) -> dict:
        """Target weights for the universe given current market states.

        Parameters
        ----------
        market_states : (N, 256) float
            Current per-asset encoded market state, rows aligned to ``tickers``.
        current_weights : (N,) float, optional
            Live portfolio weights (for the policy's weight feature + turnover).
        equity_ratio, drawdown, progress : float
            Portfolio context features (``equity/capital``, current drawdown,
            life progress); default to a neutral fully-grown state.

        Returns
        -------
        dict with ``weights`` (ticker→weight), ``cash_weight``, ``trades``
        (ticker→Δweight vs ``current_weights``) and ``raw_actions``.
        """
        market_states = np.asarray(market_states, dtype=np.float32)
        if market_states.shape != (len(self.tickers), NEXUS_OUTPUT_DIM):
            raise ValueError(
                f"market_states must be ({len(self.tickers)}, "
                f"{NEXUS_OUTPUT_DIM}); got {market_states.shape}."
            )
        state = self._build_state(
            market_states, current_weights, equity_ratio, drawdown, progress
        )
        s = torch.from_numpy(state).float().to(self.device)
        with torch.no_grad():
            sampled, _v = self.policy.sample(s, deterministic=True)
        actions = sampled.action.cpu().numpy()
        weights = decode_portfolio_weights(
            actions,
            allocation=self.allocation,
            softmax_temperature=self.softmax_temperature,
            long_only=self.long_only,
        )
        prev = (
            np.zeros(len(self.tickers))
            if current_weights is None
            else np.asarray(current_weights, dtype=np.float64)
        )
        return {
            "weights": {
                t: float(w) for t, w in zip(self.tickers, weights, strict=True)
            },
            "cash_weight": float(max(0.0, 1.0 - float(weights.sum()))),
            "trades": {
                t: float(w - p)
                for t, w, p in zip(self.tickers, weights, prev, strict=True)
            },
            "raw_actions": actions,
        }
