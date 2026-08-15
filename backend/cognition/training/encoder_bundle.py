# backend/cognition/training/encoder_bundle.py
"""Load the frozen encoder stack + data store for *real-mode* training.

The Spartan curriculum can train on real market states instead of
synthetic noise. To do that, :class:`HistoricalEpisodeGenerator` needs

* a connected :class:`~backend.data_engine.storage.timescale.TimescaleStore`
  to pull historical OHLCV windows, and
* an ``encoders`` dict shaped ``{"tft": ..., "nexus": ...}`` whose values
  are the *frozen* TFT and Deep-Fusion-Nexus models (see
  ``scenario_loader._encode_window``).

This module assembles both, reusing the same checkpoint locations and
loader conventions as the live inference services
(``perception/temporal/inference.py``, ``fusion/state_assembler.py``) so
there is a single source of truth for where weights live.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger

from backend.config.settings import Settings, get_settings
from backend.data_engine.storage.timescale import (
    TimescaleStore,
    get_timescale_store,
)
from backend.fusion.nexus import DeepFusionNexus
from backend.perception.temporal.tft_model import TemporalFusionTransformer

# Mirror the paths used by the live services.
_TFT_CHECKPOINT = Path("models/temporal/best.pt")
_NEXUS_CHECKPOINT_CANDIDATES = (
    Path("models/fusion/best.pt"),
    Path("models/fusion/best_nexus.pt"),
)


def _tft_feature_count(state_dict: dict[str, Any]) -> int | None:
    """Infer the number of input features a TFT checkpoint was trained on.

    The Variable Selection Network's ``selection_grn.fc1`` maps
    ``num_features -> hidden_dim`` so its second weight dim is the feature
    count. Returns ``None`` if the key is absent (non-TFT checkpoint).
    """
    w = state_dict.get("vsn.selection_grn.fc1.weight")
    return None if w is None else int(w.shape[1])


def _load_state_dict(
    model: torch.nn.Module, ckpt_path: Path, device: str
) -> None:
    """Load ``ckpt_path`` into ``model`` in-place.

    Raises ``RuntimeError`` with an actionable message when the checkpoint
    architecture does not match the current model — most commonly a *stale*
    encoder trained on an older feature schema (e.g. a 5-feature OHLCV TFT
    vs. the current 9-feature schema). We surface that explicitly instead of
    letting torch's raw ``Missing/Unexpected key`` dump bubble up.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        ckpt_feats = _tft_feature_count(state_dict)
        want_feats = getattr(model, "num_features", None)
        detail = ""
        if ckpt_feats is not None and want_feats is not None:
            detail = (
                f" The checkpoint was trained on {ckpt_feats} input features but the "
                f"current {type(model).__name__} expects {want_feats}."
            )
        raise RuntimeError(
            f"Checkpoint {ckpt_path} is incompatible with the current "
            f"{type(model).__name__} architecture.{detail} This is a stale checkpoint "
            "from an older feature schema — retrain the encoder on the current schema "
            "before running real-mode (--use-historical) training, or set "
            "ALLOW_RANDOM_MODELS=true to bootstrap with random encoders.\n"
            f"Underlying error: {exc}"
        ) from exc


def load_encoder_bundle(
    device: str, settings: Settings | None = None
) -> dict[str, Any]:
    """Return ``{"tft": ..., "nexus": ...}`` with frozen, eval-mode encoders.

    Raises ``FileNotFoundError`` if a checkpoint is missing and
    ``settings.ALLOW_RANDOM_MODELS`` is False — we never want to silently
    train on randomly-initialised encoders in a real-mode run.
    """
    settings = settings or get_settings()

    tft = TemporalFusionTransformer().to(device).eval()
    if _TFT_CHECKPOINT.is_file():
        _load_state_dict(tft, _TFT_CHECKPOINT, device)
        logger.info("Loaded TFT weights from {}", _TFT_CHECKPOINT)
    elif settings.ALLOW_RANDOM_MODELS:
        logger.warning(
            "TFT checkpoint missing at {}; using random weights.",
            _TFT_CHECKPOINT,
        )
    else:
        raise FileNotFoundError(
            f"TFT checkpoint missing at {_TFT_CHECKPOINT}. Train the TFT or set "
            "ALLOW_RANDOM_MODELS=true to bootstrap with random encoders."
        )

    nexus = DeepFusionNexus().to(device).eval()
    nexus_loaded = next(
        (p for p in _NEXUS_CHECKPOINT_CANDIDATES if p.is_file()), None
    )
    if nexus_loaded is not None:
        _load_state_dict(nexus, nexus_loaded, device)
        logger.info("Loaded Nexus weights from {}", nexus_loaded)
    elif settings.ALLOW_RANDOM_MODELS:
        logger.warning(
            "No Nexus checkpoint under models/fusion; using random weights."
        )
    else:
        raise FileNotFoundError(
            f"Nexus checkpoint missing (looked in {[str(p) for p in _NEXUS_CHECKPOINT_CANDIDATES]}). "
            "Train the Nexus or set ALLOW_RANDOM_MODELS=true."
        )

    # Freeze: these are evaluation-only encoders during agent training.
    for model in (tft, nexus):
        for param in model.parameters():
            param.requires_grad_(False)

    return {"tft": tft, "nexus": nexus}


def build_real_data_sources(
    device: str,
    settings: Settings | None = None,
    encoder_device: str | None = None,
) -> tuple[TimescaleStore, dict[str, Any]]:
    """Return ``(store, encoders)`` for a real-mode curriculum run.

    The store connects lazily on first query, so no async setup is needed
    here. Raises if encoder checkpoints are missing (see
    :func:`load_encoder_bundle`).

    ``encoder_device`` places the frozen TFT + Nexus on a *different* device
    from the trainable agent — typically ``"cpu"`` while the agent trains on
    ``"cuda"``. The encoders are eval-only, so running them on CPU frees the
    VRAM they would occupy for the PPO policy/optimizer at the cost of a slower
    (CPU) encode, which the background prefetch is designed to hide. Defaults to
    ``device`` (encoders co-located with the agent).
    """
    encoders = load_encoder_bundle(encoder_device or device, settings)
    store = get_timescale_store()
    return store, encoders
