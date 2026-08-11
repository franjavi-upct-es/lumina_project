"""Runtime helpers for loading the deployed PPO agent."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from loguru import logger

from backend.cognition.agent.policy_network import PolicyNetwork
from backend.cognition.agent.ppo_agent import PPOAgent
from backend.cognition.agent.uncertainty_gate import UncertaintyGate
from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM
from backend.config.settings import Settings

AGENT_CHECKPOINT = Path("models/agent/final.pt")
AGENT_MANIFEST = Path("models/agent/manifest.json")
AGENT_STATE_DIM = NEXUS_OUTPUT_DIM + 4


def _enforce_provenance(settings: Settings) -> None:
    """Refuse a synthetic-trained checkpoint in production unless allowed.

    The training manifest records ``data_mode`` ("synthetic" | "historical").
    A synthetic bootstrap model must never be served in *production* by
    accident, so block it there unless ``ALLOW_SYNTHETIC_AGENT`` (or the
    broader ``ALLOW_RANDOM_MODELS``) is set. Outside production (dev/staging,
    paper trading, smoke tests) a synthetic model is expected, so we only
    warn. A missing/unreadable manifest is unknown provenance and warned
    about, to stay compatible with checkpoints produced before manifests
    recorded ``data_mode``.
    """
    if not AGENT_MANIFEST.is_file():
        logger.warning(
            "Agent manifest missing at {}; provenance unknown.", AGENT_MANIFEST
        )
        return
    try:
        data_mode = json.loads(AGENT_MANIFEST.read_text()).get("data_mode")
    except (ValueError, OSError) as exc:
        logger.warning(
            "Could not read agent manifest ({}); provenance unknown.", exc
        )
        return
    if data_mode != "synthetic":
        return
    if settings.ALLOW_SYNTHETIC_AGENT or settings.ALLOW_RANDOM_MODELS:
        return
    if settings.ENVIRONMENT == "production":
        raise RuntimeError(
            f"Refusing to serve synthetic-trained agent ({AGENT_CHECKPOINT}; "
            "manifest data_mode='synthetic') in production. Train on historical "
            "data, or set ALLOW_SYNTHETIC_AGENT=true to deploy the bootstrap "
            "model deliberately."
        )
    logger.warning(
        "Serving a synthetic-trained agent ({}; data_mode='synthetic') in {} mode. "
        "This is a bootstrap model — not for production.",
        AGENT_CHECKPOINT,
        settings.ENVIRONMENT,
    )


def pick_device() -> str:
    """Return ``cuda`` only when a minimal CUDA probe succeeds."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        torch.zeros(1, device="cuda") + 1
        return "cuda"
    except RuntimeError as exc:
        logger.warning(
            "CUDA reports available but probe failed ({}); falling back to CPU.",
            exc,
        )
        return "cpu"


def load_agent(settings: Settings, device: str) -> PPOAgent:
    """Load the production policy checkpoint, or random weights when allowed."""
    policy = PolicyNetwork(state_dim=AGENT_STATE_DIM, action_dim=ACTION_DIM)
    if AGENT_CHECKPOINT.is_file():
        _enforce_provenance(settings)
        ckpt = torch.load(
            AGENT_CHECKPOINT, map_location=device, weights_only=True
        )
        state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        policy.load_state_dict(state_dict)
        logger.info(
            "Loaded agent weights from {} (device={})", AGENT_CHECKPOINT, device
        )
    elif settings.ALLOW_RANDOM_MODELS:
        logger.warning(
            "Agent checkpoint missing at {}; using random weights.",
            AGENT_CHECKPOINT,
        )
    else:
        raise FileNotFoundError(
            f"Agent checkpoint missing at {AGENT_CHECKPOINT}. "
            "Train the agent or set ALLOW_RANDOM_MODELS=true for synthetic smoke tests."
        )
    return PPOAgent(
        policy=policy, uncertainty_gate=UncertaintyGate(), device=device
    )
