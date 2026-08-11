"""Provenance guard: never serve a synthetic-trained agent by accident."""

from __future__ import annotations

import json

import pytest
import torch

import backend.cognition.agent.runtime as runtime
from backend.cognition.agent.policy_network import PolicyNetwork
from backend.config.constants import ACTION_DIM
from backend.config.settings import Settings


@pytest.fixture
def _checkpoint(tmp_path, monkeypatch):
    """Write a loadable final.pt and point runtime at a tmp manifest."""
    ckpt = tmp_path / "final.pt"
    manifest = tmp_path / "manifest.json"
    policy = PolicyNetwork(
        state_dim=runtime.AGENT_STATE_DIM, action_dim=ACTION_DIM
    )
    torch.save(policy.state_dict(), ckpt)
    monkeypatch.setattr(runtime, "AGENT_CHECKPOINT", ckpt)
    monkeypatch.setattr(runtime, "AGENT_MANIFEST", manifest)
    return manifest


def test_synthetic_agent_refused_in_production(_checkpoint):
    _checkpoint.write_text(json.dumps({"data_mode": "synthetic"}))
    settings = Settings(
        ENVIRONMENT="production",
        ALLOW_SYNTHETIC_AGENT=False,
        ALLOW_RANDOM_MODELS=False,
    )
    with pytest.raises(RuntimeError, match="synthetic-trained agent"):
        runtime.load_agent(settings, device="cpu")


def test_synthetic_agent_allowed_in_production_with_flag(_checkpoint):
    _checkpoint.write_text(json.dumps({"data_mode": "synthetic"}))
    settings = Settings(
        ENVIRONMENT="production",
        ALLOW_SYNTHETIC_AGENT=True,
        ALLOW_RANDOM_MODELS=False,
    )
    agent = runtime.load_agent(settings, device="cpu")
    assert agent is not None


def test_synthetic_agent_permitted_in_development(_checkpoint):
    # Outside production a synthetic bootstrap model is expected (warn-only).
    _checkpoint.write_text(json.dumps({"data_mode": "synthetic"}))
    settings = Settings(
        ENVIRONMENT="development",
        ALLOW_SYNTHETIC_AGENT=False,
        ALLOW_RANDOM_MODELS=False,
    )
    agent = runtime.load_agent(settings, device="cpu")
    assert agent is not None


def test_historical_agent_loads_in_production(_checkpoint):
    _checkpoint.write_text(json.dumps({"data_mode": "historical"}))
    settings = Settings(
        ENVIRONMENT="production",
        ALLOW_SYNTHETIC_AGENT=False,
        ALLOW_RANDOM_MODELS=False,
    )
    agent = runtime.load_agent(settings, device="cpu")
    assert agent is not None


def test_missing_manifest_is_permissive(_checkpoint):
    # No manifest written ⇒ unknown provenance ⇒ load (with a warning).
    settings = Settings(
        ENVIRONMENT="production",
        ALLOW_SYNTHETIC_AGENT=False,
        ALLOW_RANDOM_MODELS=False,
    )
    agent = runtime.load_agent(settings, device="cpu")
    assert agent is not None
