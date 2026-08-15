"""Model + dataset lineage registry."""

from __future__ import annotations

from backend.cognition.training.dataset.registry import (
    RegistryRecord,
    load_registry,
    register_model,
)


def _record(**kw) -> RegistryRecord:
    base = dict(
        checkpoint_path="models/policy.pt",
        dataset_path="data/bc.parquet",
        dataset_sha256="deadbeef",
        encoder_fingerprint="fp123",
        oracle="ma_crossover",
        seed=7,
        split="leave_tickers_out:AAPL",
        metrics={"direction_accuracy": 0.62},
    )
    base.update(kw)
    return RegistryRecord(**base)


def test_register_and_load_roundtrip(tmp_path):
    reg = tmp_path / "registry.json"
    assert load_registry(reg) == []

    register_model(_record(), registry_path=reg, mlflow_tags=False)
    register_model(_record(seed=8), registry_path=reg, mlflow_tags=False)

    records = load_registry(reg)
    assert len(records) == 2
    assert records[0].encoder_fingerprint == "fp123"
    assert records[1].seed == 8
    assert records[0].git_commit  # auto-populated
    assert records[0].metrics["direction_accuracy"] == 0.62


def test_register_appends_not_overwrites(tmp_path):
    reg = tmp_path / "registry.json"
    for i in range(3):
        register_model(_record(seed=i), registry_path=reg, mlflow_tags=False)
    assert [r.seed for r in load_registry(reg)] == [0, 1, 2]
