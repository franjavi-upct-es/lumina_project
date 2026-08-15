"""Data contracts and model adapters for article simulations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch_geometric.data import Data

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.config.constants import DIM_SEMANTIC, NEXUS_OUTPUT_DIM
from backend.fusion.nexus import DeepFusionNexus
from backend.perception.structural.gat_model import GraphEncoder
from backend.perception.temporal.tft_model import TemporalFusionTransformer

REGIME_NAMES = ("crash", "bear", "flat", "bull")
TFT_FEATURE_NAMES = ("open", "high", "low", "close", "volume")


@dataclass(slots=True)
class ArticleSimulationConfig:
    """Runtime knobs for the article simulation pipeline."""

    output_root: Path = Path("artifacts/article_sims")
    checkpoint_root: Path = Path("models")
    train_end: datetime = datetime(2015, 12, 31, tzinfo=UTC)
    val_start: datetime = datetime(2016, 1, 1, tzinfo=UTC)
    val_end: datetime = datetime(2019, 12, 31, tzinfo=UTC)
    test_start: datetime = datetime(2020, 1, 1, tzinfo=UTC)
    window_days: int = 240
    horizon_days: int = 20
    stride_days: int = 5
    scenario_window_days: int = 252
    scenario_step_days: int = 21
    batch_size: int = 128
    nexus_epochs: int = 10
    hard_epochs: int = 5
    policy_bc_epochs: int = 8
    feedback_policy_epochs: int = 6
    hard_early_stop_patience: int = 8
    hard_min_delta: float = 1e-6
    n_trajectories: int = 8
    arena_playback_multiplier: float = 1.0
    max_train_samples: int = 0
    max_eval_samples: int = 0
    max_policy_samples: int = 8192
    extra_test_scenarios: int = 0
    seed: int = 7
    device: str = "auto"
    write_checkpoints: bool = True
    scenario_names: tuple[str, ...] = (
        "train_trend_sanity",
        "val_chop_calibration",
        "test_drawdown_stress",
        "test_trend_followthrough",
    )

    def resolved_device(self) -> str:
        if self.device != "auto":
            if self.device == "cuda" and not torch.cuda.is_available():
                logger.warning(
                    "CUDA requested but unavailable; using CPU for article run"
                )
                return "cpu"
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(slots=True)
class DailyBar:
    time: datetime
    ticker: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(slots=True)
class DailyMarketData:
    bars_by_ticker: dict[str, list[DailyBar]]

    @property
    def tickers(self) -> list[str]:
        return sorted(self.bars_by_ticker)


@dataclass(slots=True)
class ArticleSample:
    ticker: str
    ticker_idx: int
    split: str
    window_start: datetime
    window_end: datetime
    target_date: datetime
    x: np.ndarray
    target_return: float
    naive_return: float
    regime: int


@dataclass(slots=True)
class ScenarioSpec:
    name: str
    split: str
    start: datetime
    end: datetime
    total_return: float
    volatility: float
    sharpe: float
    max_drawdown: float
    chop: float

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["start"] = self.start.date().isoformat()
        out["end"] = self.end.date().isoformat()
        return out


@dataclass(slots=True)
class GraphBundle:
    data: Data
    tickers: list[str]
    ticker_to_idx: dict[str, int]


class DailyNexusDemoModel(nn.Module):
    """Daily OHLCV -> TFT/GAT/Nexus -> return + regime demo heads."""

    def __init__(self) -> None:
        super().__init__()
        self.tft = TemporalFusionTransformer(
            num_features=len(TFT_FEATURE_NAMES),
            feature_names=list(TFT_FEATURE_NAMES),
        )
        self.graph = GraphEncoder()
        self.nexus = DeepFusionNexus()
        self.return_head = nn.Linear(NEXUS_OUTPUT_DIM, 1)
        self.regime_head = nn.Linear(NEXUS_OUTPUT_DIM, len(REGIME_NAMES))

    def encode_state(
        self,
        x: torch.Tensor,
        ticker_idx: torch.Tensor,
        graph_data: Data,
    ) -> torch.Tensor:
        price_emb, _ = self.tft(x)
        graph_nodes = self.graph(
            graph_data.x, graph_data.edge_index, graph_data.edge_attr
        )
        graph_emb = graph_nodes[ticker_idx]
        semantic_emb = torch.zeros(
            (x.size(0), DIM_SEMANTIC),
            dtype=x.dtype,
            device=x.device,
        )
        return self.nexus(price_emb, semantic_emb, graph_emb)["market_state"]

    def forward(
        self,
        x: torch.Tensor,
        ticker_idx: torch.Tensor,
        graph_data: Data,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = self.encode_state(x, ticker_idx, graph_data)
        pred_return = self.return_head(state).squeeze(-1)
        regime_logits = self.regime_head(state)
        return state, pred_return, regime_logits


class ArticlePolicyAgent:
    """Deterministic Arena adapter for article policy evaluation."""

    def __init__(self, policy: PolicyNetwork, device: str) -> None:
        self.policy = policy.to(device)
        self.device = device

    @torch.no_grad()
    def act(
        self,
        state: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float, float, bool]:
        del deterministic
        was_training = self.policy.training
        self.policy.eval()
        tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        params = self.policy.actor(tensor)
        if self.policy.distribution == "gaussian":
            mean, _log_std = params
            action = torch.tanh(mean)
        else:
            alpha_raw, beta_raw = params
            alpha = F.softplus(alpha_raw) + 1.0
            beta = F.softplus(beta_raw) + 1.0
            action = 2.0 * (alpha / (alpha + beta)) - 1.0
        value = self.policy.critic(tensor)
        self.policy.train(was_training)
        return (
            action.cpu().numpy().squeeze(0).astype(np.float32),
            0.0,
            float(value.item()),
            0.0,
            False,
        )
