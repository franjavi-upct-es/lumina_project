# backend/cognition/training/dataset/registry.py
"""Model + dataset lineage registry.

Every trained BC policy is recorded with the exact inputs that produced it: the
dataset content hash, the encoder fingerprint, the oracle, the git commit, the
seed, the split, and the held-out metrics. This is what makes a result
*reproducible and auditable* months later — given a registry record you can
rebuild the dataset (same seed + commit) and retrain the identical policy.

Records append to ``models/registry.json``; when an MLflow run is active they
are also mirrored as run tags (MLflow is already wired by the curriculum).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, Field

from backend.cognition.training.dataset.schema import git_commit_hash

_REGISTRY_PATH: Path = Path("models/registry.json")


class RegistryRecord(BaseModel):
    """One trained-policy lineage entry."""

    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    git_commit: str = Field(default_factory=git_commit_hash)
    checkpoint_path: str
    dataset_path: str
    dataset_sha256: str | None = None
    encoder_fingerprint: str
    oracle: str
    seed: int
    split: str
    """Human description of the split used to select/evaluate (e.g. 'leave_tickers_out:AAPL')."""
    metrics: dict[str, float] = Field(default_factory=dict)
    notes: str = ""


def register_model(
    record: RegistryRecord,
    *,
    registry_path: Path | str = _REGISTRY_PATH,
    mlflow_tags: bool = True,
) -> RegistryRecord:
    """Append ``record`` to the JSON registry and mirror to MLflow if active."""
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_registry(registry_path)
    records.append(record)
    registry_path.write_text(
        json.dumps([r.model_dump() for r in records], indent=2)
    )
    logger.success(
        "Registered policy {} → {}", record.checkpoint_path, registry_path
    )

    if mlflow_tags:
        _mirror_to_mlflow(record)
    return record


def load_registry(
    registry_path: Path | str = _REGISTRY_PATH,
) -> list[RegistryRecord]:
    """Load all registry records (empty list if the file does not exist)."""
    registry_path = Path(registry_path)
    if not registry_path.is_file():
        return []
    raw = json.loads(registry_path.read_text())
    return [RegistryRecord.model_validate(r) for r in raw]


def _mirror_to_mlflow(record: RegistryRecord) -> None:
    """Set lineage tags on the active MLflow run, if any (best-effort)."""
    try:
        import mlflow

        if mlflow.active_run() is None:
            return
        mlflow.set_tags(
            {
                "dataset_sha256": record.dataset_sha256 or "",
                "encoder_fingerprint": record.encoder_fingerprint,
                "oracle": record.oracle,
                "git_commit": record.git_commit,
                "split": record.split,
            }
        )
    except Exception as exc:  # pragma: no cover - mlflow optional/offline
        logger.warning("Could not mirror registry record to MLflow: {}", exc)
