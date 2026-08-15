# backend/cognition/training/dataset/schema.py
"""On-disk contract for a Behavioural-Cloning dataset.

A dataset is a single Parquet file plus a sidecar ``<name>.manifest.json``.
The Parquet holds one row per ``(episode, step)`` BC sample with fixed-width
``state``/``action`` array columns and full provenance (ticker, timestamp,
regime). The manifest captures everything needed to *reproduce and trust* the
dataset: the schema version, the git commit, the **encoder fingerprint** that
produced the states, the oracle that labelled them, the seed, and the content
hash of the Parquet.

Why a manifest?
===============
The old flow saved bare ``states/actions/weights`` arrays. Nothing recorded
which encoder weights produced the 256-d ``market_state`` embeddings, so a
retrained encoder silently invalidated every stored state. Here the encoder
fingerprint is part of the contract: the loader refuses (or warns) when a
dataset's fingerprint does not match the live encoders.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from backend.config.constants import ACTION_DIM, NEXUS_OUTPUT_DIM

SCHEMA_VERSION: str = "1.0"

# Canonical layout — identical to the agent's serving input contract so a BC
# checkpoint drops straight into PolicyNetwork.
PORTFOLIO_DIM: int = 4
STATE_DIM: int = (
    NEXUS_OUTPUT_DIM + PORTFOLIO_DIM
)  # 256 market_state + 4 portfolio = 260
ACTION_NAMES: tuple[str, ...] = ("direction", "urgency", "sizing", "stop")
assert len(ACTION_NAMES) == ACTION_DIM, "ACTION_NAMES must match ACTION_DIM"

# Parquet column names (kept here so builder/loader never disagree).
COL_STATE: str = "state"
COL_ACTION: str = "action"
COL_WEIGHT: str = "weight"
COL_TICKER: str = "ticker"
COL_TIMESTAMP: str = "timestamp"
COL_REGIME: str = "regime"
COL_EPISODE: str = "episode_id"
COL_STEP: str = "step"

MANIFEST_SUFFIX: str = ".manifest.json"


def git_commit_hash() -> str:
    """Best-effort current git commit, or ``"unknown"`` outside a checkout."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file's bytes (for the dataset content hash)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class OracleSpec(BaseModel):
    """Identifies the deterministic policy that produced the action labels."""

    name: str
    params: dict[str, float] = Field(default_factory=dict)


class NormalizationStats(BaseModel):
    """Per-feature standardisation stats, fit on the *training* split only."""

    mean: list[float]
    std: list[float]


class DatasetManifest(BaseModel):
    """Reproducibility + provenance record sidecar to the dataset Parquet."""

    schema_version: str = SCHEMA_VERSION
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    git_commit: str = Field(default_factory=git_commit_hash)
    encoder_fingerprint: str
    """Fingerprint of the TFT+Nexus weights that produced the states
    (see ``scenario_loader._encoder_fingerprint``). ``"none"`` for random/synthetic."""
    source: str = "real_episode"
    """How the data was generated. ``real_episode`` = HistoricalEpisodeGenerator."""
    freq: str = "1d"
    episode_length: int = 240
    oracle: OracleSpec
    tickers: list[str] = Field(default_factory=list)
    n_samples: int = 0
    state_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    action_names: list[str] = Field(default_factory=lambda: list(ACTION_NAMES))
    seed: int = 0
    per_timestep_encoding: bool = False
    dataset_sha256: str | None = None
    normalization: NormalizationStats | None = None

    # --------------------------------------------------------------
    @staticmethod
    def manifest_path(dataset_path: Path | str) -> Path:
        """Sidecar path for a given dataset Parquet path."""
        p = Path(dataset_path)
        return p.with_name(p.name + MANIFEST_SUFFIX)

    def write(self, dataset_path: Path | str) -> Path:
        """Write the manifest sidecar next to ``dataset_path``; return its path."""
        out = self.manifest_path(dataset_path)
        out.write_text(self.model_dump_json(indent=2))
        return out

    @classmethod
    def read(cls, dataset_path: Path | str) -> DatasetManifest:
        """Load the manifest sidecar for a dataset Parquet."""
        path = cls.manifest_path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset manifest missing at {path}. This dataset predates the "
                "versioned BC schema or was written incompletely; rebuild it with "
                "scripts/build_bc_dataset.py."
            )
        return cls.model_validate_json(path.read_text())
